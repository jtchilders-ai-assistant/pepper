#include "apes_interface.h"
#include "cuts.h"
#include "settings.h"
#include "sm.h"

// TODO: replace these with functions from sm.h
bool isjet(int pid)
{
  if ((-5 <= pid && pid <= 5) || pid == 21)
    return true;
  return false;
}
bool isLepton(int pid)
{
  if (pid == 11 || pid == -11)
    return true;
  return false;
}

std::vector<int> combine(int i, int j)
{
  // TODO: Can we easily extract this from our recursion?
  if ((i == 21 && j == 23) || (i == 23 && j == 21))
    return {};
  if (i == 21 && j == 21)
    return {21};
  if ((i == 11 && j == -11) || (i == -11 && j == 11))
    return {23};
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

void Apes::set_model_masses(apes::Model& model)
{
  // We need to tell Apes, which particles are combinable, as well as their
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

apes::Cuts Apes::init_cuts(const detail::Cuts_data& cuts,
                           const std::vector<int>& particles,
                           const apes::Model& model)
{
  // Initialise the internal cuts of the PS generator. Apes has internal dR
  // cuts, internal pt cuts and smin cuts for the internal propagators.
  apes::Cuts internal_cuts;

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
    if (isLepton(particles[i])) {
      if (i1 == -1)
        i1 = idx;
      else
        i2 = idx;
    }
  }

  if (i1 != -1 && i2 != -1)
    internal_cuts.smin[i1 | i2] = pow(cuts.ll_m_min,2);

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

Apes::Apes(const Process& proc, const Settings& s)
    : Phase_space_generator {s.e_cms}, _flux_factor {1.0 / (2 * e_cms * e_cms)}
{
  // init Apes model
  apes::Model model(combine);
  set_model_masses(model);

  // create vector of particles we need for the Apes init
  // TODO: we can probably use a reference to the proc particle container
  std::vector<int> particles;
  for (int i {0}; i < proc.n_ptcl(); ++i)
    particles.push_back(proc.particle_all_outgoing(i));

  // // init Apes internal generation cuts
  auto Apes_cuts = init_cuts(s.cuts, particles, model);

  // init Apes settings
  auto settings = s.ps_generator_settings;

  // construct channels, last number is the number of s-channels
  auto mappings = apes::ConstructChannels(s.e_cms, particles, model, Apes_cuts,
                                          settings.n_s_channels);

  // TODO: synchronize random number generation
  apes::Random::Instance().Seed(4);

  // Setup integrator
  for (auto& mapping : mappings) {
    apes::Channel<apes::FourVector> channel;
    channel.mapping = std::move(mapping);
    // The constructor takes the number of integration dimensions and the
    // number of bins for vegas to start with.
    apes::AdaptiveMap map(channel.mapping->NDims(), settings.start_vegas_bins);
    // The constructor takes the adaptive map and settings (found in the
    // VegasParams struct).
    channel.integrator = apes::Vegas(map, apes::VegasParams {});
    integrand.AddChannel(std::move(channel));
  }

  integrator = apes::MultiChannel(integrand.NDims(), integrand.NChannels(), {});

  // set some of the remaining multi-channel parameters
  auto& params = integrator.Parameters();
  params.max_bins = settings.max_vegas_bins;
  params.should_optimize = true;

  nchannels = integrator.NChannels();
  ndims = integrator.Dimensions();
  train_data.resize(nchannels);

  // TODO: clear the contents of these, when we are done training
  should_optimise = true;
  ichannel.resize(s.batch_size);
  ps_weight.resize(s.batch_size);
  rans.resize(s.batch_size, std::vector<double>(ndims));
  densities.resize(s.batch_size, std::vector<double>(nchannels));
}

void Apes::fill_momenta(Event_data& evt) const
{
  // construct container to store points
  // TODO: maybe promote these to class members to save init time
  const size_t n = evt.n_ptcl();
  std::vector<apes::FourVector> point(n);

  for (int i {0}; i < evt.batch_size(); ++i) {
    // generate Apes point and remember which channel produced this point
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

void Apes::update_weights(Event_data& evt) const
{
  const size_t n = evt.n_ptcl();
  std::vector<apes::FourVector> point(n);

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

    // TODO: add non-training mode in which case we don't need the training
    // information
    double wgt;
    if (should_optimise) {
      wgt = integrator.GenerateWeight(integrand, point, ichannel[i],
                                      densities[i], rans[i]);
    } else {
      wgt = integrator.GenerateWeight(integrand, point, -1);
    }
    ps_weight[i] = wgt;
    evt.w(i) = wgt;
  }
}

void Apes::optimise()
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

void Apes::add_training_data(Event_data& evt)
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

void Apes::stop_optimisation()
{
  should_optimise = false;

  // free training memor
  train_data.resize(0);
  ichannel.resize(0);
  ps_weight.resize(0);
  rans.resize(0);
  densities.resize(0);
}
