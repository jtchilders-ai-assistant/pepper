#include "process.h"
#include "config.h"
#include "event_data.h"
#include "paths.h"
#include "rng.h"
#include "settings.h"
#include <filesystem>
#include <numeric>

namespace fs = std::filesystem;

Process::Process(const Settings& s, const SM_parameters& sm)
    : _summing_enabled {false},
      should_optimise {true},
      diagnostic_output_enabled {s.diagnostic_output_enabled}
{
  // TODO: finalise extracting optimisation data handling (for adapting the
  // selection weights) from Generator to this class

  // TODO: replace the file read-in with a native mapping construction
  if (s.process_file != "") {

    // search for the file, first locally, then in the data_path
    std::ifstream process_file;
    if (fs::exists(s.process_file)) {
      process_file.open(s.process_file);
    }
    else if (fs::exists(s.data_path + "/" + s.process_file)) {
      process_file.open(s.data_path + "/" + s.process_file);
    }
    else {
      ERROR("Process file `" + s.process_file + "` not found. Abort.");
      abort();
    }

    std::string line;
    int current_flavour_process_index {-1};
    while (std::getline(process_file, line)) {
      if (line[0] == '#')
        continue;
      size_t delim_pos = line.find(",");
      int flavour_process_index = std::stoi(line.substr(0, delim_pos));
      auto spec = line.substr(delim_pos + 1);
      if (flavour_process_index != current_flavour_process_index) {
        // add new flavour process
        procs.emplace_back(spec, sm);
        perms.emplace_back(procs.back());
        colour_summers.emplace_back(procs.back().qcd_only_uid(),
                                    perms.back().n_qcd(), s);
        unweighters.emplace_back(-1);
        ps_gens.emplace_back(create_phase_space_generator(s, procs.back()));
        weight_histograms.push_back(make_weight_histogram());

        current_flavour_process_index = flavour_process_index;
        DEBUG("Adding flavour process ", spec);
      }
      else {
        // add mapping
        procs.back().add_flavour_channel(spec);
        DEBUG("-> Adding flavour channel ", spec);
      }
    }
    process_file.close();
    _uid = fs::path{s.process_file}.stem();
  }
  else {
    for (const auto& spec : s.process_specs) {
      procs.emplace_back(spec, sm);
      perms.emplace_back(procs.back());
      colour_summers.emplace_back(procs.back().qcd_only_uid(),
                                  perms.back().n_qcd(), s);
      unweighters.emplace_back(-1);
      ps_gens.emplace_back(create_phase_space_generator(s, procs.back()));
      weight_histograms.push_back(make_weight_histogram());
    }
    _uid = join(procs, ",");
  }

  // make sure at least one process has been initialised
  if (procs.empty()) {
    ERROR("No process has been found. Abort.");
    abort();
  }

  n = procs.front().n_ptcl();
  _n_procs = procs.size();
  if (_n_procs < 2)
    _summing_enabled = true;
  selection_weights.resize(_n_procs, 1.0 / double(_n_procs));

  // set up helicity masking
  const int n_helicities {
      Helicity_configurations {s.helicity_settings, n}.n_helicities()};
  helicities_masks.resize(_n_procs, Helicity_configurations_mask {n_helicities});
  if (s.helicity_settings.cached_summing()) {
    for (int p {0}; p < _n_procs; ++p) {
      const int final_idx {perms[p].get_final()};
      // Disable all helicities with "-" at this position, because the
      // corresponding amplitudes are calculated along with the corresponding "+"
      // configuration at that index for cached summing, by re-using the (n -
      // 1)-current excluding the 1-current at this position (effectively doing
      // the final contraction of the BG recursion twice, without re-calculating
      // the unchanging (n - 1)-current unnecessarily).
      for (int i {0}; i < n_helicities; ++i) {
        if (calculate_helicity(i, final_idx) == Helicity::minus)
          helicities_masks[p].set_enabled(i, false);
      }
    }
  }
  if (s.helicity_settings.parity_symmetric_summing()) {
    for (int p {0}; p < _n_procs; ++p) {
      const int final_idx {perms[p].get_final()};
      int idx {0};
      // Do not use the same index as for cached summing, such that both
      // optimisations can be combined.
      while (idx == final_idx)
        idx++;
      // Disable all helicities with "-" at this position, because the
      // corresponding amplitudes are calculated along with the corresponding "+"
      // configuration at that index for parity-symmetric summing,
      // by simply making use of the fact that QCD and QED amplitudes are
      // symmetric under the parity transformation, i.e. symmetric under flipping
      // all helicities. Hence, we can calculate one half of the amplitudes, and
      // then multiply with a factor of 2.0 at the end.
      for (int i {0}; i < n_helicities; ++i) {
        if (calculate_helicity(i, idx) == Helicity::minus)
          helicities_masks[p].set_enabled(i, false);
      }
    }
  }

  Paths::create_paths(s, *this);

  // try to load w_max from the cache
  // TODO: On MPI, we should load this only on the main rank, and then
  // broadcast.
  fs::path unweighting_path {Paths::cache + "/unweighting"};
  if (fs::exists(unweighting_path) &&
      s.phase_space_settings.use_cached_results_if_possible) {
    VERBOSE("Will use cached results ...");
    std::ifstream file {unweighting_path.string()};

    file >> _expected_efficiency;
    VERBOSE("-> expected overall efficiency: ", _expected_efficiency * 100, " %");

    std::vector<double> w_max(_n_procs);
    for (int i {0}; i < _n_procs; ++i) {
      file >> w_max[i];
      VERBOSE("-> ", procs[i].uid(), ": w_max = ", w_max[i]);
      unweighters[i].w_max = w_max[i];
    }

    set_selection_weights_from_stream(file);

    should_optimise = false;
  }
}

void Process::start_optimisation()
{
  assert(should_optimise);
}

void Process::stop_optimisation(double mean_weight, int n_trials,
                                double expected_efficiency)
{
  _expected_efficiency = expected_efficiency;
  should_optimise = false;

  if (Mpi::is_main_rank()) {
    fs::path unweighting_path {Paths::cache + "/unweighting"};
    std::ofstream file {unweighting_path.string()};

    file << expected_efficiency << '\n';

    for (int i {0}; i < _n_procs; ++i)
      file << unweighters[i].w_max << '\n';

    write_selection_weights_to_stream(file);

    if (diagnostic_output_enabled) {
      // output weight histogram in CSV format
      std::ofstream f {Paths::diagnostics + "/weight_histogram.dat"};
      f << "#mean_weight=" << mean_weight << '\n';
      f << "#n_events=" << n_trials << '\n';
      f << "Weight (left bin edge),Number of events\n";
      // TODO: output *all* weight histograms, not just the first
      for (auto x : indexed(weight_histograms[0], boost::histogram::coverage::all)) {
        f << x.bin(0) << ',' << *x << '\n';
      }
    }
  }
}

int Process::max_n_perm() const
{
  int max_n {0};
  for (const auto& perm : perms)
    max_n = std::max(max_n, perm.n());
  return max_n;
}

int Process::max_n_active_helicities() const
{
  int max_n {0};
  for (const auto& mask : helicities_masks)
    max_n = std::max(max_n, mask.n_enabled());
  return max_n;
}

void Process::update_particles(Event_data& evt) const
{
  // TODO: We should try to extract `Flavour_process_data` and `Batch_data` from
  // `Event_data`, perhaps even put them into shared memory when using
  // CUDA.
  for (int i {0}; i < evt.n_ptcl(); ++i) {
    evt.ptcl(i) = procs[_current].particle_all_outgoing(i);
  }
  evt.push_particles_to_device();
}

void Process::update_enabled_helicities(Event_data& evt) const
{
  helicities_masks[_current].update(evt);
}

void Process::full_reset()
{
  _current = -1;
  _last = -1;
  needs_reset = false;
}

void Process::reset()
{
  _current = -1;
  needs_reset = false;
}

bool Process::advance(Event_data& evt)
{
  if (needs_reset)
    return false;
  if (_summing_enabled) {
    if (_current == _n_procs - 1) {
      needs_reset = true;
      return false;
    }
    _current++;
  }
  else {
    if (_current >= 0) {
      needs_reset = true;
      return false;
    }
    else {
      // TODO: add support for process sampling on CUDA devices
      // The random number drawn by r_proc will be retrieved from the host
      // data, but the random numbers are only generated on device. So, either
      // we add a trivial sampling kernel (but then we need to push the
      // selection weights) or we pull the single random number from the
      // device, or we use host-generated random numbers in this case.
#if CUDA_FOUND
      ERROR("Flavour_process sampling is not yet supported on CUDA devices.");
      std::exit(1);
#endif
      const double r {evt.r_proc()};
      double selector {0.0};
      for (int i {0}; i < _n_procs; ++i) {
        selector += selection_weights[i];
        if (selector > r) {
          _current = i;
          break;
        }
      }
    }
  }
  if (_current != _last) {
    evt.proc_idx = _current;
    update_enabled_helicities(evt);
    update_particles(evt);
    _last = _current;
  }
  return true;
}

void Process::set_selection_weights_from_means(
    const std::vector<MC_result>& results)
{
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] = results[i].mean();
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::set_selection_weights_from_variances(
    const std::vector<MC_result>& results)
{
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] = pow(results[i].stddev(), 2.0);
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::set_selection_weights_from_weight_maxs(
    const std::vector<double>& w_max)
{
  if(w_max.size() != selection_weights.size())
    ERROR("Sizes of selection weights and max weights do not match.");
  const double sum {
      std::accumulate(w_max.cbegin(), w_max.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i)
    selection_weights[i] = w_max[i] / sum;

  // TODO: Rename this function to reflect that it also updates the unweighting.
  for (int i {0}; i < _n_procs; ++i) {
    unweighters[i].w_max = w_max[i];
    // we need to reapply the selection weights after the unweighting is done
    unweighters[i].weight_factor = selection_weights[i];
  }
}

void Process::set_selection_weights_from_stream(std::istream& s)
{
  for (int i{0}; i < _n_procs; ++i) {
    s >> selection_weights[i];
  }
}

void Process::write_selection_weights_to_stream(std::ostream& s)
{
  for (int i{0}; i < _n_procs; ++i) {
    s << selection_weights[i] << '\n';
  }
}
