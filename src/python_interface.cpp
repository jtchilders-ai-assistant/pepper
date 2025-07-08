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
    Timer timer;

    Settings_reader settings_reader;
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
      VERBOSE("");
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

    Timing::finalise(timer.elapsed());
    Timing::print_durations(std::cout);
  }

  void processRng(double* rans_ptr, std::size_t rns_data_size,
                  double* output_ptr, std::size_t output_data_size)
  {

    typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>> ViewType;
    ViewType input_view(rans_ptr, rns_data_size);
    ViewType output_view(output_ptr, output_data_size);

    Event_handle& evt = gen->event_data();
    // Ensure all random numbers are filled before replacing momentum and
    // helicity random numbers
    gen->fill_random_numbers(evt);

    // TODO: Figure out how to remove these copies
    const int phase_space_rand_numbers = evt.device.n_phase_space_random_numbers;
    const int batch_size = evt.device.batch_size;
    // Replace momenta random numbers
    for (int imom = 0; imom < phase_space_rand_numbers; ++imom) {
      for (int iev = 0; iev < batch_size; ++iev) {
        evt.device.set_r_mom(iev, imom, input_view(imom * batch_size + iev));
      }
    }
    
    // Replace helicity random numbers
    const int n_helicity_blocks = evt.device.n_helicity_blocks;
    for (int iev = 0; iev < n_helicity_blocks; ++iev) {
      evt.device.set_r_hel(iev, input_view(phase_space_rand_numbers * batch_size + iev));
    }

    gen->external_batch();
    Kokkos::View<double*> u_result = gen->event_data().device.me2;
    Kokkos::deep_copy(output_view, u_result);
    Kokkos::fence();

  }

  int* argc;
  char** argv {nullptr};
  Settings settings;
  SM_parameters sm;
  std::unique_ptr<Generator> gen;
};

// Constructor and destructor for PythonInterface
//  Calls the Impl constructor
//  Initializes rn_per_batch and data_batch_size
Pepper::PythonInterface::PythonInterface(int& argc, char** argv)
    : pimpl {std::make_unique<Impl>(argc, argv)}
{
  Event_handle& _evt = pimpl->gen->event_data();

  int _phase_space_rand_numbers = _evt.device.n_phase_space_random_numbers;
  int _n_helicity_blocks = _evt.device.n_helicity_blocks;
  
  _batch_size = pimpl->settings.batch_size;
  _rn_per_batch = _phase_space_rand_numbers * _batch_size + _n_helicity_blocks;

}

Pepper::PythonInterface::~PythonInterface() = default;

std::string Pepper::PythonInterface::version()
{
  return Msg::version_string();
}

void Pepper::PythonInterface::processRng(uintptr_t input_data_ptr,
                                          std::size_t input_data_size,
                                          uintptr_t output_data_ptr,
                                          std::size_t output_data_size)
{
  double* input_ptr = reinterpret_cast<double*>(input_data_ptr);
  double* output_ptr = reinterpret_cast<double*>(output_data_ptr);



  if (input_data_size != _rn_per_batch) {
    throw std::runtime_error("Input data size does not match expected size: "
                             + std::to_string(input_data_size) + " != "
                             + std::to_string(_rn_per_batch));
  }

  if (output_data_size != _batch_size) {
    throw std::runtime_error("Output data size does not match expected size: "
                             + std::to_string(output_data_size) + " != "
                             + std::to_string(_batch_size));
  }

  pimpl->processRng(input_ptr, input_data_size, output_ptr, output_data_size);
}


void Pepper::PythonInterface::finalize()
{
  VERBOSE("");
  STATUS("Finalising Python Interface ...");
}