#include "chili_interface.h"
#include "cuts.h"
#include "mpi.h"
#include "paths.h"
#include "settings.h"
#include "sm.h"
#include <filesystem>

PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "Chili/Tools/MPI.hh"
#include "Chili/Integrator/Statistics.hh"
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

namespace fs = std::filesystem;  

std::vector<int> combine(int i, int j)
{
  // TODO: Can we easily extract this from our recursion?
  if ((i == 21 && j == 23) || (i == 23 && j == 21))
    return {};
  if (i == 21 && j == 21)
    return {21};
  if ((i == 11 && j == -11) || (i == -11 && j == 11))
    return {22, 23};
  if (i == -j) {
    return {21};
  }
  else if (i != j) {
    if ((i == 21 && is_quark(j)) || i == 23) {
      return {j};
    }
    else if ((j == 21 && is_quark(i)) || j == 23) {
      return {i};
    }
  }
  return {};
}

void Chili::set_model_masses(chili::Model& model)
{
  // We need to tell Chili, which particles are combinable, as well as their
  // respective masses and widths.
  // TODO: either take this from sm, or use the same model throughout

  // add massless quarks
  for (int i {0}; i < 6; ++i) {
    model.Mass(i)   = 0;
    model.Mass(-i)  = 0;
    model.Width(i)  = 0;
    model.Width(-i) = 0;
  }

  // Bosons
  model.Mass(21) = 0;
  model.Width(21) = 0;

  model.Mass(22) = 0;
  model.Width(22) = 0;

  model.Mass(23) = 91;
  model.Width(23) = 2.5;

  // QED
  model.Mass(11) = 0;
  model.Mass(-11) = 0;
  model.Width(11) = 0;
  model.Width(-11)= 0;

  // massive quarks
  model.Mass(6)  = 173.21;
  model.Mass(-6) = 173.21;
  model.Width(6) = 5;
  model.Width(-6) = 5;
}

chili::Cuts Chili::init_cuts(const detail::Cuts_data& cuts,
                           const std::vector<int>& particles,
                           const chili::Model& model)
{
  // Initialise the internal cuts of the PS generator. Chili has internal dR
  // cuts, internal pt cuts and smin cuts for the internal propagators.
  chili::Cuts internal_cuts;

  // internal s_external cuts
  for (size_t i {2}; i < particles.size(); ++i)
    internal_cuts.sexternal.push_back(pow(model.Mass(particles[i]), 2));

  // internal dR cuts
  for (auto f1 : particles) {
    for (auto f2 : particles) {
      bool v1 = (std::abs(f1) <= 5 || (f1 == 21 || f1 == 22));
      bool v2 = (std::abs(f2) <= 5 || (f2 == 21 || f2 == 22));
      if (v1 && v2)
        internal_cuts.deltaR[{f1, f2}] = cuts.dR_min;
      else
        internal_cuts.deltaR[{f1, f2}] = 0.;
    }
  }

  // add particles that can be generated internally, but are not part of the
  // external particles (e.g. gluons via qqb -> g)
  // TODO: Repeat this for EW particles; is the treatment the same?
  for (auto f1 : particles) {
    bool v1 = (std::abs(f1) <= 5 || (f1 == 21 || f1 == 22));
    if (v1) {
      internal_cuts.deltaR[{21, f1}] = cuts.dR_min;
      internal_cuts.deltaR[{f1, 21}] = cuts.dR_min;
    }
    else {
      internal_cuts.deltaR[{21, f1}] = 0.;
      internal_cuts.deltaR[{f1, 21}] = 0.;
    }
  }
  internal_cuts.deltaR[{21, 21}] = cuts.dR_min;

  for (auto f1 : particles) {
    internal_cuts.deltaR[{23, f1}] = 0.;
    internal_cuts.deltaR[{f1, 23}] = 0.;
  }

  // internal smin cuts
  for (size_t i {0}; i < particles.size(); ++i)
    internal_cuts.smin[1 << i] = pow(model.Mass(particles[i]), 2);

  // add smin cut to boson for lepton pair
  int i1 = -1;
  int i2 = -1;
  for (size_t i = 0; i < particles.size(); ++i) {
    int idx = 1 << i;
    if (is_lepton(particles[i])) {
      if (i1 == -1)
        i1 = idx;
      else
        i2 = idx;
    }
  }

  if (i1 != -1 && i2 != -1)
    internal_cuts.smin[i1 | i2] = cuts.ll_m2_min;

  // internal pT_min cut
  for (size_t i = 0; i < particles.size(); ++i) {
    if (std::abs(particles[i]) <= 5 ||
        (particles[i] == 21 || particles[i] == 22))
      internal_cuts.ptmin[1 << i] = cuts.pT_min;
    else
      internal_cuts.ptmin[1 << i] = 0.;
  }

  // internal etamax cut
  // TODO: do we need to be able to read this in?
  double etamax = 99;
  for (size_t i = 0; i < particles.size(); ++i)
    internal_cuts.etamax[1 << i] = etamax;

  return internal_cuts;
}

Chili::Chili(const Flavour_process& proc, const Settings& s)
    : Phase_space_generator {s.e_cms},
      seed_offset {s.seed_offset}
{
  // init Chili MPI support once
#if MPI_FOUND
  static bool mpi_initialised {false};
  if (!mpi_initialised) {
    auto &mpi = chili::MPIHandler::Instance();
    MPI_Type_contiguous(6, MPI_DOUBLE, &stats_type);
    MPI_Type_contiguous(1, MPI_DOUBLE, &double_type);
    mpi.RegisterType<chili::StatsData>(stats_type);
    mpi.RegisterType<double>(double_type);
    mpi.RegisterOp<chili::StatsAdd>();
    mpi.RegisterOp<chili::Add>();
    mpi_initialised = true;
  }
#endif

  // init Chili model
  chili::Model model(combine);
  set_model_masses(model);

  // create vector of particles we need for the Chili init
  // TODO: we can probably use a reference to the proc particle container
  std::vector<int> particles;
  for (int i {0}; i < proc.n_ptcl(); ++i)
    particles.push_back(proc.particle_all_outgoing(i));

  // // init Chili internal generation cuts
  auto Chili_cuts = init_cuts(s.cuts, particles, model);

  // init Chili settings
  auto settings = s.phase_space_settings.generator_settings;

  // construct channels, last number is the number of s-channels
  auto mappings = chili::ConstructChannels(s.e_cms, particles, model, Chili_cuts,
                                          settings.n_s_channels);

  // Setup integrator
  for (auto& mapping : mappings) {
    chili::Channel<chili::FourVector> channel;
    channel.mapping = std::move(mapping);
    // The constructor takes the number of integration dimensions and the
    // number of bins for vegas to start with.
    chili::AdaptiveMap map(channel.mapping->NDims(), settings.start_vegas_bins);
    // The constructor takes the adaptive map and settings (found in the
    // VegasParams struct).
    channel.integrator = chili::Vegas(map, chili::VegasParams {});
    integrand.AddChannel(std::move(channel));
  }

  integrator = chili::MultiChannel(integrand.NDims(), integrand.NChannels(), {});

  // set some of the remaining multi-channel parameters
  auto& params = integrator.Parameters();
  params.max_bins = settings.max_vegas_bins;
  params.beta = 1.0;
  params.should_optimize = true;

  nchannels = integrator.NChannels();
  ndims = integrator.Dimensions();

  should_optimise = true;
  train_data.resize(nchannels);
  ichannel.resize(s.batch_size);
  ps_weight.resize(s.batch_size);
  rans.resize(s.batch_size, std::vector<double>(ndims));
  densities.resize(s.batch_size, std::vector<double>(nchannels));
}

Chili::~Chili()
{
#if MPI_FOUND
  static bool mpi_finalised {false};
  if (!mpi_finalised) {
    MPI_Type_free(&stats_type);
    MPI_Type_free(&double_type);
    mpi_finalised = true;
  }
#endif
}

void Chili::fill_momenta(Event_data& evt) const
{
  // construct container to store points
  // TODO: maybe promote these to class members to save init time
  const size_t n = evt.n_ptcl();
  std::vector<chili::FourVector> point(n);

  for (int i {0}; i < evt.batch_size(); ++i) {
    // generate Chili point and remember which channel produced this point
    // TODO: when not in training, we do not need the channel information
    ichannel[i] = integrator.GeneratePoint(integrand, point);

    // fill point into data structure
    for (size_t p {0}; p < n; ++p) {
      evt.e(i, p) = point[p][0];
      evt.px(i, p) = point[p][1];
      evt.py(i, p) = point[p][2];
      evt.pz(i, p) = point[p][3];
    }
    evt.x1(i) = std::abs(point[0][0] / (e_cms / 2));
    evt.x2(i) = std::abs(point[1][0] / (e_cms / 2));
  }
}

void Chili::update_weights(Event_data& evt) const
{
  const size_t n = evt.n_ptcl();
  std::vector<chili::FourVector> point(n);

  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0)
      continue;

    // fill point into data structure
    for (size_t p {0}; p < n; ++p) {
      point[p][0] = evt.e(i, p);
      point[p][1] = evt.px(i, p);
      point[p][2] = evt.py(i, p);
      point[p][3] = evt.pz(i, p);
    }

    double wgt;
    if (should_optimise) {
      wgt = integrator.GenerateWeight(integrand, point, ichannel[i],
                                      densities[i], rans[i]);
    }
    else {
      wgt = integrator.GenerateWeight(integrand, point, -1);
    }
    ps_weight[i] = wgt;
    evt.w(i) = wgt;
  }
}

void Chili::optimise()
{
  // this should only be called when the integrator has not been frozen
  if (!should_optimise) {
    ERROR(
        "Phase space generator tried to optimise although it has been frozen");
    ERROR("Skipping the optimisation");
    return;
  }
  integrator.Train(integrand, train_data);

  // reset everything that needs resetting
  std::fill(train_data.begin(), train_data.end(), 0);
  need_init = true;
}

void Chili::add_training_data(Event_data& evt)
{
  // this should only be called when the integrator has not been frozen
  if (!should_optimise) {
    ERROR(
        "Phase space generator tried to optimise although it has been frozen");
    ERROR("Skipping the optimisation");
    return;
  }

  // this should happen after the pdf etc have been added to the weights
  if (need_init) {
    integrand.InitializeTrain();
    need_init = false;
  }

  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0)
      continue;
    integrator.AddTrainData(integrand, ichannel[i], evt.w(i) * evt.me2(i),
                            ps_weight[i], train_data, rans[i], densities[i]);
  }
}

void Chili::stop_optimisation()
{
  should_optimise = false;

  // clear data only required for optimisation
  train_data.clear();
  ichannel.clear();
  ps_weight.clear();
  rans.clear();
  densities.clear();
}

void Chili::reset_rng()
{
  chili::Random::Instance().Seed(4UL + seed_offset + Mpi::rank());
}

void Chili::write_to_cache(const std::string& procname)
{
  fs::path out_path {Paths::cache + "/Chili/"};
  fs::create_directories({out_path});
  integrator.SaveAs(integrand, out_path.string() + procname + ".chili");
}

void Chili::read_from_cache(const std::string& procname)
{
  fs::path out_path {Paths::cache + "/Chili/"};
  fs::create_directories({out_path});
  integrator.LoadFrom(integrand, out_path.string() + procname + ".chili");
}
