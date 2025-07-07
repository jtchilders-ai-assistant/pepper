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

struct Pepper::Python_Interface::Impl {

  Impl(int& _argc, char** _argv)
  {
    Mpi::initialise_and_register_finalise();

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
  }

  template <typename MemSpace, typename MemTrait>
  void evaluate(const Kokkos::View<double*, MemSpace, MemTrait>& rans,
                Kokkos::View<double*, MemSpace, MemTrait>& output_view)
  {
    Event_handle& evt = gen->event_data();
    // Ensure all random numbers are filled before replacing momentum and
    // helicity random numbers
    gen->fill_random_numbers(evt);

    // TODO: Figure out how to remove these copies
    const int N = evt.device.n_phase_space_random_numbers;
    const int batch_size = evt.device.batch_size;
    // Replace momenta random numbers
    for (int imom = 0; imom < N; ++imom) {
      for (int iev = 0; iev < evt.device.batch_size; ++iev) {
        evt.device.set_r_mom(iev, imom, rans(imom * batch_size + iev));
      }
    }
    // Replace helicity random numbers
    for (int iev = 0; iev < batch_size; ++iev) {
      evt.device.set_r_hel(iev, rans(N * batch_size + iev));
    }

    gen->external_batch();
    STATUS("Using generator...");
    Kokkos::View<double*, MemSpace> u_result = gen->event_data().device.me2;
    Kokkos::deep_copy(output_view, u_result);
  }

  template <typename MemSpace, typename MemTrait>
  void
  evaluate_dummy(const Kokkos::View<double*, MemSpace, MemTrait>& input_view,
                 Kokkos::View<double*, MemSpace, MemTrait>& output_view)
  {
    Kokkos::parallel_for(
        "scale_data", output_view.extent(0), KOKKOS_LAMBDA(const int i) {
          output_view(i) = input_view(i) * 2.0f; // Example operation
        });
  }

  void processRng(double* input_ptr, std::size_t input_data_size,
                  double* output_ptr, std::size_t output_data_size)
  {

    // Type alias for Kokkos::View with unmanaged memory traits
    typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        ViewType;

    // From double* to Kokkos::View
    ViewType input_view(input_ptr, input_data_size);
    ViewType output_view(output_ptr, output_data_size);

    STATUS("Processing...");
    evaluate(input_view, output_view);
    Kokkos::fence();
    STATUS("Done.");
  }

  void dummyProcess(double* input_ptr, std::size_t input_data_size,
                    double* output_ptr, std::size_t output_data_size)
  {

    // Type alias for Kokkos::View with unmanaged memory traits
    typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        ViewType;

    // From double* to Kokkos::View
    ViewType input_view(input_ptr, input_data_size);
    ViewType output_view(output_ptr, output_data_size);

    STATUS("Processing...");
    evaluate_dummy(input_view, output_view);
    Kokkos::fence();
    STATUS("Done.");
  }

  int* argc;
  char** argv {nullptr};
  Settings settings;
  SM_parameters sm;
  std::unique_ptr<Generator> gen;
};

// Constructor and destructor for Python_Interface
//  Calls the Impl constructor
//  Initializes rn_per_batch and data_batch_size
Pepper::Python_Interface::Python_Interface(int& argc, char** argv)
    : pimpl {std::make_unique<Impl>(argc, argv)}
{
  auto evt = pimpl->gen->event_data();
  rn_per_batch =
      evt.device.n_phase_space_random_numbers * evt.device.batch_size + 1;
  data_batch_size = pimpl->settings.batch_size;
}

Pepper::Python_Interface::~Python_Interface() = default;

std::string Pepper::Python_Interface::version()
{
  return Msg::version_string();
}

void Pepper::Python_Interface::processRng(uintptr_t input_data_ptr,
                                          std::size_t input_data_size,
                                          uintptr_t output_data_ptr,
                                          std::size_t output_data_size)
{
  double* input_ptr = reinterpret_cast<double*>(input_data_ptr);
  double* output_ptr = reinterpret_cast<double*>(output_data_ptr);

  pimpl->processRng(input_ptr, input_data_size, output_ptr, output_data_size);
}

void Pepper::Python_Interface::dummyProcess(uintptr_t input_data_ptr,
                                            std::size_t input_data_size,
                                            uintptr_t output_data_ptr,
                                            std::size_t output_data_size)
{
  double* input_ptr = reinterpret_cast<double*>(input_data_ptr);
  double* output_ptr = reinterpret_cast<double*>(output_data_ptr);

  pimpl->dummyProcess(input_ptr, input_data_size, output_ptr, output_data_size);
}

void Pepper::Python_Interface::finalize()
{
  // destroy the pimpl
  VERBOSE("");
  STATUS("Finalising Python Interface ...");
}