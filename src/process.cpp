#include "process.h"
#include "config.h"
#include "event_data.h"
#include "paths.h"
#include "rng.h"
#include "settings.h"
#include <filesystem>
#include <numeric>

namespace fs = std::filesystem;

Process::Process(Settings& s, const SM_parameters& sm)
    : diagnostic_output_enabled {s.diagnostic_output_enabled}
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
        unweighters.emplace_back();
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
      unweighters.emplace_back();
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

  Paths::create_paths(s, *this);

  for (int i{0}; i < _n_procs; ++i)
    colour_summers.emplace_back(procs[i], perms[i].n_qcd(), s);

  // validate (and potentially adjust) settings for the constructed process
  if (procs[0].n_lepton_pairs() > 0 && sm.ew.z_enabled &&
      (s.helicity_settings.summing_options &
       Helicity_summing_option::parity_symmetric)) {
    WARN_ONCE(
        "Parity symmetric helicity summation (`-O p` or "
        "`--helicity-summing-options parity_symmetric`) can not be used for "
        "processes that involve EW interactions such as \"", procs[0], "\", "
        "and will thus be ignored.");
    s.helicity_settings.summing_options ^=
        Helicity_summing_option::parity_symmetric;
  }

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

  // TODO: On MPI, we should load the data below only on the main rank, and
  // then broadcast, to reduce file I/O.
  if (s.phase_space_settings.use_cached_results_if_possible) {

    // try to load event generation data from the cache
    fs::path evtgen_path {Paths::cache + "/event_generation"};
    if (fs::exists(evtgen_path)) {
      VERBOSE("Will use cached event generation optimisation results ...");
      std::ifstream file {evtgen_path.string()};

      file >> _expected_efficiency;
      VERBOSE("-> expected overall efficiency: ", _expected_efficiency * 100, " %");

      partial_mean_weights.resize(_n_procs);
      for (int i {0}; i < _n_procs; ++i) {
        file >> partial_mean_weights[i];
        VERBOSE("-> ", procs[i].uid(), ": w_mean = ", partial_mean_weights[i]);
      }

      set_selection_weights_from_stream(file);

      should_optimise_event_generation = false;
    }

    // try to load unweighting data from the cache, if needed
    if (!s.unweighting_disabled) {
      fs::path unweighting_path {Paths::cache + "/event_unweighting"};
      if (fs::exists(unweighting_path)) {
        VERBOSE("Will use cached event unweighting optimisation results ...");
        std::ifstream file {unweighting_path.string()};

        file >> _expected_efficiency;
        VERBOSE("-> expected overall efficiency: ", _expected_efficiency * 100, " %");

        partial_max_weights.resize(_n_procs);
        for (int i {0}; i < _n_procs; ++i) {
          file >> partial_max_weights[i];
          VERBOSE("-> ", procs[i].uid(), ": w_max = ", partial_max_weights[i]);
        }

        set_selection_weights_from_stream(file);

        for (int i {0}; i < _n_procs; ++i) {
          unweighters[i].w_max = partial_max_weights[i] * sampling_factor(i);
        }

        should_optimise_event_unweighting = false;
      }
    }

  }
}

void Process::start_optimisation()
{
  optimising = true;
  result.clear();
  partial_results.resize(_n_procs);
  partial_mean_weights.resize(_n_procs, 0.0);

  // init helicity optimisation
  // TODO: this should only happen in case we are helicity sampling, but
  // currently the process does not know about that ...
  for (int i {0}; i < _n_procs; ++i) {
    const size_t active_hels = helicities_masks[i].n_enabled();
    procs[i].helicity_mc_results().resize(active_hels);
    procs[i].init_default_selection_weights(active_hels);
  }

}

void Process::stop_optimisation()
{
  optimising = false;
  should_optimise_event_generation = false;
  should_optimise_helicity_integrator = false;
  for (int i {0}; i < _n_procs; ++i) {
    partial_mean_weights[i] =
        partial_results[i].sum / partial_results[i].n_nonzero;
    ps_generator(i)->stop_optimisation();
  }
  partial_results.clear();
  phasespace_efficiency = double(result.n_nonzero) / result.n_trials;
  _expected_efficiency = phasespace_efficiency;

  for (int i {0}; i < _n_procs; ++i) {
    procs[i].helicity_mc_results().clear();
  }

  // TODO: also write helicity selection weights to file
  if (Mpi::is_main_rank()) {
    fs::path evtgen_path {Paths::cache + "/event_generation"};
    std::ofstream file {evtgen_path.string()};

    file << _expected_efficiency << '\n';

    for (int i {0}; i < _n_procs; ++i)
      file << partial_mean_weights[i] << '\n';

    write_selection_weights_to_stream(file);
  }
}

void Process::start_integration()
{
  integrating = true;
  partial_find_max_results.resize(_n_procs);
  partial_max_weights.resize(_n_procs, std::numeric_limits<double>::lowest());
  partial_results.resize(_n_procs);
}

void Process::stop_integration()
{
  // synchronise histograms from all workers
  for (int i {0}; i < _n_procs; ++i) {
    for (auto x : indexed(weight_histograms[i], boost::histogram::coverage::all)) {
      double n_entries {*x};
      Mpi::sum_d(n_entries);
      if (Mpi::is_main_rank())
        weight_histograms[i].at(x.index()) = n_entries;
    }
  }

  for (int i {0}; i < _n_procs; ++i) {
    const auto res_i = partial_find_max_results[i];
    const double non_overweight_weight_sum {0.999 * res_i.mean()};
    const auto& h_i = weight_histograms[i];
    const double mean_weight_i = res_i.sum / res_i.n_nonzero;
    double sum {0.0};
    double w_max_from_histo {1.0e6 * mean_weight_i};
    double last_nonzero {w_max_from_histo};
    for (auto x : indexed(h_i, boost::histogram::coverage::all)) {
      sum += (*x) * x.bin(0).lower();
      if (sum >= non_overweight_weight_sum) {
        w_max_from_histo = x.bin(0).upper() * mean_weight_i;
        break;
      }
      if ((*x) > 0)
        last_nonzero = x.bin(0).upper() * mean_weight_i;
    }
    w_max_from_histo = std::min(w_max_from_histo, last_nonzero);
    // If we select the last filled bin to determine w_max_from_histo and then
    // take the right bin edge, we have w_max_from_histo > w_max. In that case,
    // we just use w_max.
    Mpi::max_d(partial_max_weights[i]);
    partial_max_weights[i] = std::min(partial_max_weights[i], w_max_from_histo);
    Mpi::cast_d(partial_max_weights[i]);
    // TODO: Use w (= phase space weight * me2) instead of w (= phase space
    // weight), such that we do not need to multiply w and me2 whenever we want
    // to get the full event weight.
  }

  // set up unweighting
  set_selection_weights_from_weight_maxima();

  const double mean_weight {result.sum / result.n_nonzero};
  const double overall_w_max {*std::max_element(partial_max_weights.cbegin(),
                                                partial_max_weights.cend())};
  const double unweighting_efficiency = mean_weight / overall_w_max;
  _expected_efficiency = phasespace_efficiency * unweighting_efficiency;

  if (Mpi::is_main_rank()) {
    fs::path unweighting_path {Paths::cache + "/event_unweighting"};
    std::ofstream file {unweighting_path.string()};

    file << _expected_efficiency << '\n';

    for (int i {0}; i < _n_procs; ++i)
      file << unweighters[i].w_max / sampling_factor(i) << '\n';

    write_selection_weights_to_stream(file);

    if (diagnostic_output_enabled) {
      for (int i {0}; i < _n_procs; ++i) {
        // output weight histogram in CSV format
        std::ofstream f {Paths::diagnostics + "/weight_histogram_" +
                         procs[i].uid() + ".csv"};
        f << "#mean_weight=" << partial_mean_weights[i] << '\n';
        f << "#n_events=" << partial_results[i].n_trials << '\n';
        f << "Weight (left bin edge),Number of events\n";
        for (auto x :
             indexed(weight_histograms[i], boost::histogram::coverage::all)) {
          f << x.bin(0) << ',' << *x << '\n';
        }
      }
    }
  }
  VERBOSE("-> maximum weights: ", partial_max_weights);
  // compute and print the partial unweighting efficiencies
  // as well as the expected mean unweighting efficiencies
  const double sum_of_wmax {std::accumulate(partial_max_weights.cbegin(),
                                            partial_max_weights.cend(), 0.0)};
  double mean_unw_eff {0};
  VERBOSE("Expected unweighting efficiencies:");
  for (int i {0}; i < _n_procs; ++i) {
    const auto res_i = partial_find_max_results[i];
    const double mean_weight_i = res_i.sum / res_i.n_nonzero;
    mean_unw_eff += mean_weight_i / sum_of_wmax;
    VERBOSE(" -> ", procs[i].uid(),
            ", unw eff = ", mean_weight_i / partial_max_weights[i] * 100, " %");
  }
  // compute estimate mean unw. eff
  VERBOSE(" -> mean : ", mean_unw_eff * 100, " %");

  integrating = false;
  should_optimise_event_unweighting = false;
  partial_find_max_results.clear();
  partial_mean_weights.clear();
}

void Process::start_iteration()
{
  if (partial_iter_results.empty())
    partial_iter_results.resize(_n_procs);
  else
    for (auto& res : partial_iter_results)
      res.clear();
}

void Process::stop_iteration()
{
  for (int i {0}; i < _n_procs; ++i) {
    partial_iter_results[i].mpi_sum();
    partial_results[i] += partial_iter_results[i];
    if (integrating)
      partial_find_max_results[i] += partial_iter_results[i];
  }

  iter_result.mpi_sum();
  result += iter_result;
  iter_result.clear();

  int idx = 0;
  for (auto res : partial_results) {
    double rel_unc {1.0};
    if (res.mean() != 0.0)
      rel_unc = res.stddev() / res.mean();
    if (Msg::verbosity > Msg::Verbosity::info) {
      std::cerr << "  -> " << procs[idx].uid() << " " << Msg::green
                << res.mean() << " +- " << res.stddev() << " pb" << Msg::reset
                << " (" << rel_unc * 100.0 << " %"
                << ")\n";
    }
    idx++;
  }

  // adapt phase space generator
  if (optimising)
    for (int i {0}; i < _n_procs; ++i)
      ps_generator(i)->optimise();
}

void Process::update_iter_stats(int n_trials, int n_passed)
{
  partial_iter_results[_current].n_trials += n_trials;
  partial_iter_results[_current].n_nonzero_after_cuts += n_passed;
  partial_iter_results[_current].n_nonzero += n_passed;

  iter_result.n_trials += n_trials;
  iter_result.n_nonzero_after_cuts += n_passed;
  iter_result.n_nonzero += n_passed;
}

void Process::update_iter_weights(double summed_weight)
{
  const double weight {summed_weight / sampling_factor()};

  partial_iter_results[_current].sum += weight;
  partial_iter_results[_current].sum2 += weight * weight;

  iter_result.sum += summed_weight;
  iter_result.sum2 += summed_weight * summed_weight;

  // Fill flavour-process dependent results / histogramms
  if (weight != 0.0 && integrating) {
    weight_histograms[_current](summed_weight / partial_mean_weights[_current]);
    partial_max_weights[_current] =
        std::max(partial_max_weights[_current], summed_weight);
  }
}

void Process::update_helicity_weights(Event_data& evt) const
{
  auto hels = evt.active_hel_conf_idx();
  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0.0)
      continue;
    int block = i / HELICITY_BLOCK_SIZE;
    const int hel = hels[block];
    auto sel_wgt = procs[_current].helicity_selection_weights(hel);
    evt.w(i) *= 1.0 / (sel_wgt * n_active_helicities());
  }
}

void Process::add_helicity_training_data_to_flavour_process(int helicity,
                                                            double weight)
{
  procs[_current].add_helicity_training_data(helicity, weight);
}

void Process::optimise_helicity_selection_weights() {
  for (auto& flavor_proc : procs)
    flavor_proc.set_selection_weights_from_variances();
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

void Process::update_helicity_selection_weights(Event_data& evt) const
{
  // TODO: Don't resize every time. We can probably only init once to the
  // maximal lenght (that is 2^n) and only fill the relevant entries
  // afterwards.
  evt.h.helicity_selection_weights.resize(n_active_helicities());
  for (int i {0}; i < n_active_helicities(); ++i)
    evt.h.helicity_selection_weights[i] =
        procs[_current].helicity_selection_weights(i);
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

  // TODO: Is this really the right place here?
  update_helicity_selection_weights(evt);

  if (_current != _last) {
    evt.proc_idx = _current;
    update_enabled_helicities(evt);
    update_particles(evt);
    _last = _current;
  }
  return true;
}

void Process::set_selection_weights_from_means()
{
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] = partial_results[i].mean();
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::set_selection_weights_from_variances()
{
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] = pow(partial_results[i].stddev(), 2.0);
  }
  const double sum {std::accumulate(selection_weights.cbegin(),
                                    selection_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i) {
    selection_weights[i] /= sum;
  }
}

void Process::set_selection_weights_from_weight_maxima()
{
  if(partial_max_weights.size() != selection_weights.size())
    ERROR("Sizes of selection weights and max weights do not match.");
  const double sum {std::accumulate(partial_max_weights.cbegin(),
                                    partial_max_weights.cend(), 0.0)};
  for (int i {0}; i < _n_procs; ++i)
    selection_weights[i] = partial_max_weights[i] / sum;

  // TODO: Rename this function to reflect that it also updates the unweighting.
  for (int i {0}; i < _n_procs; ++i) {
    unweighters[i].w_max = partial_max_weights[i] * sampling_factor(i);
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
