#include "pepper/sampler.h"

#include "citations.h"


std::string Pepper::ExternalSampler::version()
{
  return Msg::version_string();
}

struct Pepper::ExternalSampler::Impl {
  Impl(int& _argc, char** _argv)
  {
      MPI::initialise_and_register_finalise();
      Pepper_kokkos::initialise_and_register_finalise(_argc, _argv);

      run_settings.read(_argc, _argv);
      Msg::configure(run_settings);

      validate_and_sync_particle_properties_with_pdf_info(run_settings);
      gen{run_settings, sm};
  }

  Kokkos::View<double*> evaluate(const Kokkos::View<double**>& x)
  {
  }

  int* argc;
  char** argv {nullptr};
  Settings run_settings;
  SM_parameters sm;
  Generator gen;
};

Pepper::ExternalSampler::ExternalSampler(int& argc, char** argv):
  pimpl{std::make_unique<Impl>(argc, argv)}
{
}

Kokkos::View<double*> Pepper::ExternalSampler::evaluate(const Kokkos::View<double**>& x)
{
  return pimpl->evaluate(x);
}
