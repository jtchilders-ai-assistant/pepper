#ifndef PEPPER_PROCESS_GROUP_H
#define PEPPER_PROCESS_GROUP_H

#include "colour_summer.h"
#include "flavour_process.h"
#include "helicity_configurations.h"
#include "helicity_configurations_mask.h"
#include "histogram.h"
#include "permutations.h"
#include "rambo.h"
#include "unweighter.h"
#include "utilities.h"
#include <memory>

class Process {

public:
  Process(Settings&, const SM_parameters&);

  void update_enabled_helicities(Event_data&) const;
  void update_helicity_selection_weights(Event_data&) const;
  void update_particles(Event_data&) const;
  void update_helicity_weights(Event_data&) const;

  // selection weights
  void set_selection_weights_from_means();
  void set_selection_weights_from_variances();
  void set_selection_weights_from_weight_maxima();
  void set_selection_weights_from_stream(std::istream&);
  void write_selection_weights_to_stream(std::ostream&);

  // FIXME: We probably need phase-space generators for all processes, not just
  // for the ones of the first process of the process group, this is just a
  // mock-up to test single-process setups.
  Phase_space_generator* ps_generator() const
  {
    const int id = _current ? _current != -1 : 0;
    return ps_gens[id].get();
  }
  Phase_space_generator* ps_generator(int i) const { return ps_gens[i].get(); }

  const Permutations& permutations() const { return perms[_current]; }
  const Colour_summer& colour_summer() const
  {
    return colour_summers[_current];
  }

  const Unweighter& unweighter() const { return unweighters[_current]; }

  Weight_histogram& weight_histogram()
  {
    return weight_histograms[_current];
  }

  Weight_histogram& weight_histogram(int i)
  {
    return weight_histograms[i];
  }

  std::string uid() const { return _uid; }
  std::string current_uid() const { return procs[_current].uid(); }

  int n_ptcl() const { return n; };
  int n_lepton_pairs() const { return procs.front().n_lepton_pairs(); };
  int max_n_perm() const;
  int max_n_active_helicities() const;
  const Helicity_configurations_mask& helicity_mask() const
  {
    return helicities_masks[_current];
  }
  int n_active_helicities() const
  {
    return helicities_masks[_current].n_enabled();
  }
  void set_helicity_enabled(int idx, bool flag)
  {
    helicities_masks[_current].set_enabled(idx, flag);
  }

  double averaging_factor(const Helicity_settings& s) const
  {
    return procs[_current].averaging_factor(s);
  }
  double coupling_factor() const
  {
    return procs[_current].coupling_factor();
  }
  double initial_state_symmetry_factor() const
  {
    return procs[_current].initial_state_symmetry_factor();
  }
  double final_state_symmetry_factor() const
  {
    return procs[_current].final_state_symmetry_factor();
  }
  double sampling_factor() const
  {
    double fac {1.0};
    if (!_summing_enabled) {
      fac *= 1.0 / selection_weights[_current];
    }
    return fac;
  }
  double sampling_factor(int i) const
  {
    double fac {1.0};
    if (!_summing_enabled) {
      fac *= 1.0 / selection_weights[i];
    }
    return fac;
  }

  double selection_weight(int i) const { return selection_weights[i]; }

  void reset_me2(Event_data& evt) const
  {
    colour_summers[_current].reset_me2(evt);
  }

  void full_reset();
  void reset();
  bool advance(Event_data&);

  bool summing_enabled() const { return _summing_enabled; }
  void set_summing_enabled(bool flag) { _summing_enabled = flag; }

  int current() const { return _current; }
  Flavour_process& current_flavour_process() { return procs[_current]; }
  int n_procs() const { return _n_procs; }

  Flavour_process& get(int i) { return procs[i]; }
  const Flavour_process& operator[](int i) { return procs[i]; }

  void set_fixed_momenta(std::vector<Vec4> mom)
  {
    for (auto& ps_gen : ps_gens)
      ps_gen->set_fixed_momenta(mom);
  }

  bool is_optimised_for_event_generation() const
  {
    return !should_optimise_event_generation;
  }
  bool is_optimised_for_event_unweighting() const
  {
    return !should_optimise_event_unweighting;
  }
  void start_optimisation();
  void stop_optimisation();
  void start_integration();
  void stop_integration();
  void start_iteration();
  void stop_iteration();
  void update_iter_stats(int n_trials, int n_passed);
  void update_iter_weights(double weight);

  double expected_efficiency() const { return _expected_efficiency; }

  // optimisation
  // TODO: These member variables should not be exposed.
  MC_result result;
  MC_result iter_result;
  std::vector<MC_result> partial_results;
  std::vector<double> partial_max_weights;
  bool optimising {false};
  bool integrating {false};

private:
  std::string _uid;
  int _n_procs {0};
  int n {0};
  int _current {-1};
  int _last {-1};
  bool needs_reset {false};

  std::vector<Flavour_process> procs;
  std::vector<Permutations> perms;
  std::vector<Colour_summer> colour_summers;
  std::vector<Helicity_configurations_mask> helicities_masks;
  std::vector<std::unique_ptr<Phase_space_generator>> ps_gens;
  std::vector<Unweighter> unweighters;

  // optimisation
  bool should_optimise_event_generation {true};
  bool should_optimise_event_unweighting {true};
  std::vector<Weight_histogram> weight_histograms;
  std::vector<MC_result> partial_find_max_results;
  std::vector<MC_result> partial_iter_results;
  std::vector<double> partial_mean_weights;
  double phasespace_efficiency {1.0};

  // summing and sampling
  bool _summing_enabled {false};
  double _expected_efficiency {1.0};
  std::vector<double> selection_weights;

  bool diagnostic_output_enabled;
};

#endif
