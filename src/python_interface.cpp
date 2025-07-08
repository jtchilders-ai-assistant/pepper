#include "pepper/python_interface.h"

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "mpi.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "settings_reader.h"
#include "timing.h"

struct Pepper::PythonInterface::Impl {

  Impl(int& _argc, char** _argv)
  {

    Mpi::initialise_and_register_finalise();
    Timing::initialise();
    double _start_time = timer.elapsed();

    settings_reader.read(settings, _argc, _argv, "pepper");
    Msg::configure(settings);
    Pepper_kokkos::initialise_and_register_finalise(settings, _argc, _argv);

    if (Mpi::is_main_rank()) {
      Msg::print_banner();
      STATUS("Determine paths ...");
      if (settings_reader.did_read_from_stdin())
        INFO("Runcard: <standard input>");
      else if (!settings_reader.ini_path().empty())
        INFO("Runcard: ", settings_reader.ini_path());
      INFO("Data: ", settings.data_path);
      VERBOSE("Done");
    }

    STATUS("Prepare parallel execution ...");
    Kokkos::DefaultExecutionSpace {}.print_configuration(std::cerr);
    const int n_ranks {Mpi::n_ranks()};
    if (n_ranks > 1)
      INFO(n_ranks, " MPI ranks join the swarm");
    if (Kokkos::device_id() != -1)
      INFO("Kokkos device #", Kokkos::device_id(), " joins the swarm");
    VERBOSE("Done");
    VERBOSE("");

    // Generator settings
    validate_and_sync_particle_properties_with_pdf_info(settings);
    gen = std::make_unique<Generator>(settings, sm);

    Timing::register_duration({Timing::Task::Initialisation},
                              timer.elapsed() - _start_time);
  }

  void finalize()
  {

    Timing::finalise(timer.elapsed());
    // Duplicated code from main.cpp
    if (Mpi::is_main_rank()) {
      Citations::register_citation("Pepper v" PROJECT_VERSION,
                                   PEPPER_INSPIRE_TEXKEY);
      std::ofstream citations_file {"pepper_citations.tex"};
      Citations::print_citations(citations_file);
      if (settings.diagnostic_output_enabled) {
        settings_reader.write_resolved_settings();
        std::ofstream timers_file {Paths::process_diagnostics + "/timers.csv"};
        STATUS("Durations printed to ",
               (Paths::process_diagnostics + "/timers.csv"));
        Timing::print_durations(timers_file);
        std::ofstream occurrences_file {Paths::process_diagnostics +
                                        "/occurrences.csv"};
        Run_statistics::print_occurrences(occurrences_file);
      }
    }
    STATUS("Finalizing Pepper ...");
    INFO("Please cite the references listed in \"pepper_citations.tex\".");
  }

  void processRng(double* rans_ptr, std::size_t rns_data_size,
                  double* output_ptr, std::size_t output_data_size)
  {

    double _start_time = timer.elapsed();
    typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        ViewType;
    ViewType input_view(rans_ptr, rns_data_size);
    ViewType output_view(output_ptr, output_data_size);

    Event_handle& evt = gen->event_data();
    // Ensure all random numbers are filled before replacing momentum and
    // helicity random numbers
    gen->fill_random_numbers(evt);

    // TODO: Figure out how to remove these copies
    const int phase_space_rand_numbers =
        evt.device.n_phase_space_random_numbers;
    const int batch_size = evt.device.batch_size;
    // Replace momenta random numbers
    for (int imom = 0; imom < phase_space_rand_numbers; ++imom) {
      for (int iev = 0; iev < batch_size; ++iev) {
        evt.device.set_r_mom(iev, imom, input_view(imom * batch_size + iev));
      }
    }

    // Replace helicity random numbers
    const int n_helicity_blocks = evt.device.n_helicity_blocks;
    for (int iblock = 0; iblock < n_helicity_blocks; ++iblock) {
      evt.device.set_r_hel(
          iblock, input_view(phase_space_rand_numbers * batch_size + iblock));
    }

    gen->external_batch();
    Kokkos::View<double*> u_result = gen->event_data().device.me2;
    Kokkos::deep_copy(output_view, u_result);
    Kokkos::fence();

    Timing::register_duration({Timing::Task::Event_generation,
                               Timing::Task::External_states_construction},
                              timer.elapsed() - _start_time);
  }

  int* argc;
  char** argv {nullptr};
  Settings settings;
  SM_parameters sm;
  std::unique_ptr<Generator> gen;
  Settings_reader settings_reader;
  Timer timer;
};

// Constructor and destructor for PythonInterface
//  Calls the Impl constructor
//  Initializes rn_per_batch and data_batch_size
Pepper::PythonInterface::PythonInterface(int& argc, char** argv)
    : pimpl {std::make_unique<Impl>(argc, argv)}
{
  Event_handle& _evt = pimpl->gen->event_data();

  _batch_size = pimpl->settings.batch_size;
  _rn_per_batch = _evt.device.n_phase_space_random_numbers * _batch_size +
                  _evt.device.n_helicity_blocks;
}

Pepper::PythonInterface::~PythonInterface() = default;

std::string Pepper::PythonInterface::version() { return Msg::version_string(); }

void Pepper::PythonInterface::processRng(uintptr_t input_data_ptr,
                                         std::size_t input_data_size,
                                         uintptr_t output_data_ptr,
                                         std::size_t output_data_size)
{
  double* input_ptr = reinterpret_cast<double*>(input_data_ptr);
  double* output_ptr = reinterpret_cast<double*>(output_data_ptr);

  if (input_data_size != _rn_per_batch) {
    throw std::runtime_error("Input data size does not match expected size: " +
                             std::to_string(input_data_size) +
                             " != " + std::to_string(_rn_per_batch));
  }

  if (output_data_size != _batch_size) {
    throw std::runtime_error("Output data size does not match expected size: " +
                             std::to_string(output_data_size) +
                             " != " + std::to_string(_batch_size));
  }

  pimpl->processRng(input_ptr, input_data_size, output_ptr, output_data_size);
}

void Pepper::PythonInterface::finalize() { pimpl->finalize(); }