#include "process_integrator.h"
#include "mpi.h"
#include "paths.h"
#include "process.h"

#include <fstream>

Process_integrator::Process_integrator(Process& _proc,
                                       bool _diagnostic_output_enabled)
    : proc {_proc},
      diagnostic_output_enabled {_diagnostic_output_enabled}
{
  // create one weight histogram per flavour process group
  const int n_procs {proc.n_procs()};
  for (int i {0}; i < n_procs; i++) {
    weight_histograms.push_back(make_weight_histogram());
  }
}

void Process_integrator::start() { proc.start_integration(); }

void Process_integrator::stop()
{
  // synchronise histograms from all workers
  const int n_procs {proc.n_procs()};
  for (int i {0}; i < n_procs; ++i) {
    for (auto x : indexed(weight_histograms[i], boost::histogram::coverage::all)) {
      double n_entries {*x};
      Mpi::sum_d(n_entries);
      if (Mpi::is_main_rank())
        weight_histograms[i].at(x.index()) = n_entries;
    }
  }

  // find maximum weight for each flavour process group, applying the condition
  // that only one permille of the cross section is allowed to come from events
  // with a weight larger than that maximum weight (epsilon prescription)
  for (int i {0}; i < n_procs; ++i) {
    const auto& res_i = proc.partial_find_max_results[i];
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
    Mpi::max_d(proc.partial_max_weights[i]);
    proc.partial_max_weights[i] =
        std::min(proc.partial_max_weights[i], w_max_from_histo);
    Mpi::cast_d(proc.partial_max_weights[i]);
  }

  if (Mpi::is_main_rank()) {
    if (diagnostic_output_enabled) {
      for (int i {0}; i < n_procs; ++i) {
        // output weight histogram in CSV format
        std::ofstream f {Paths::diagnostics + "/weight_histogram_" +
                         proc[i].uid() + ".csv"};
        f << "#mean_weight=" << proc.partial_mean_weights[i] << '\n';
        f << "#n_events=" << proc.partial_find_max_results[i].n_nonzero << '\n';
        f << "Weight (left bin edge),Number of events\n";
        for (auto x :
             indexed(weight_histograms[i], boost::histogram::coverage::all)) {
          f << x.bin(0) << ',' << *x << '\n';
        }
      }
    }
  }

  proc.stop_integration();
}

void Process_integrator::add_weight(double weight)
{
  if (weight != 0.0) {
    const int idx {proc.current()};
    weight_histograms[idx](std::abs(weight / proc.partial_mean_weights[idx]));
  }

  proc.update_iter_weights(weight);
}
