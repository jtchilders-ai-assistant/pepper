#include "pepper/sampler.h"

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "mpi.h"
#include "paths.h"
#include "pdf_and_alpha_s.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "timing.h"

std::string Pepper::Python_Interface::version()
{
  return Msg::version_string();
}

struct Pepper::Python_Interface::Impl {
  Impl(int& _argc, char** _argv)
  {
      Mpi::initialise_and_register_finalise();
      Pepper_kokkos::initialise_and_register_finalise(_argc, _argv);

      run_settings.read(_argc, _argv);
      Msg::configure(run_settings);

      validate_and_sync_particle_properties_with_pdf_info(run_settings);
      gen = std::make_unique<Generator>(run_settings, sm);
  }

  template <typename MemSpace, typename MemTrait>
  Kokkos::View<double*, MemSpace> evaluate(const Kokkos::View<double*, MemSpace, MemTrait>& rans)
  {
    auto &evt = gen->event_data();
    // Ensure all random numbers are filled before replacing momentum and helicity random numbers
    gen->fill_rng(evt);
    // TODO: Figure out how to remove this copy
    for(int iev = 0; iev < evt.device.batch_size; ++iev) {
      for(int imom = 0; imom < evt.device.n_phase_space_random_numbers; ++imom) {
        evt.device.set_r_mom(iev, imom, rans(imom*evt.device.batch_size + iev));
      }
      evt.device.set_r_hel(iev, rans(evt.device.n_phase_space_random_numbers*evt.device.batch_size + iev));
    }
    gen->external_batch();
    return gen->event_data().device.me2;
  }

  int* argc;
  char** argv {nullptr};
  Settings run_settings;
  SM_parameters sm;
  std::unique_ptr<Generator> gen;
};

Pepper::Python_Interface::Python_Interface(int& argc, char** argv):
  pimpl{std::make_unique<Impl>(argc, argv)}
{
  auto evt = pimpl->gen->event_data();
  rn_per_batch = evt.device.n_phase_space_random_numbers*evt.device.batch_size + 1;
  data_batch_size = pimpl->run_settings.batch_size;
}

Pepper::Python_Interface::~Python_Interface() = default;

template <typename MemSpace, typename MemTrait>
Kokkos::View<double*, MemSpace> Pepper::Python_Interface::evaluate(const Kokkos::View<double*, MemSpace, MemTrait>& x)
{
  return pimpl->evaluate(x);
}

template Kokkos::View<double*, Kokkos::DefaultExecutionSpace>
  Pepper::Python_Interface::evaluate<Kokkos::DefaultExecutionSpace>
    (const Kokkos::View<double*, Kokkos::DefaultExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> &x);
