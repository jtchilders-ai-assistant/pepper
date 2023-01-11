#include "apes_interface.h"

#if APES_FOUND && !CUDA_FOUND
bool isjet(int pid){
  if((-5 <= pid and pid <= 5) or pid == 21) return true;
  return false;
}

bool isLepton(int pid){
  if(pid == 11 or pid == -11) return true;
  return false;
}


std::vector<int> combine(int i, int j) {
  if((i == 21 && j == 23) || (i == 23 && j == 21)) return {};
  if(i == 21 && j == 21) return {21};
  if((i == 11 and j == -11) or (i==-11 and j == 11)) return {23};
  if(i == -j) {
    return {21};
  } else if (i != j) {
    if((i == 21 and isjet(j)) or i == 23) {
      return {j};
    } else if((j == 21 and isjet(i)) or j == 23){
      return {i};
    }
  }
  return {};
}

void Apes::set_model_masses(apes::Model& model){
  // Init Model, we need to tell Apes, which particles are combinable,
  // as well as their respecive masses and width's
  // TODO either take this from sm, or use the same model throughout

  // add massless quarks
  for(int i{0}; i<6; ++i){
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

apes::Cuts Apes::init_cuts(detail::apes_cuts& cuts,std::vector<int>& particles,
                           apes::Model model){
  // Init the internal cuts of the PS generator
  // Apes has internal dR cuts, internal pt cuts and smin cuts for the internal
  // propagators
  apes::Cuts internal_cuts;

  // internal s_external cuts
  for(size_t i = 2; i < particles.size(); ++i)
    internal_cuts.sexternal.push_back(pow(model.Mass(particles[i]),0));

  // internal dR cuts
  for(auto f1 : particles){
    for(auto f2 : particles) {
      bool v1 = (std::abs(f1) <=5 or (f1 == 21 or f1 == 22));
      bool v2 = (std::abs(f2) <=5 or (f2 == 21 or f2 == 22));
      if(v1 and v2)
        internal_cuts.deltaR[{f1, f2}] = cuts.dR;
      else
        internal_cuts.deltaR[{f1, f2}] = 0.;
    }
  }

  // internal smin cuts
  for(size_t i = 0; i < particles.size(); ++i)
    internal_cuts.smin[1<<i] = pow(model.Mass(particles[i]),2);

  // add smin cut to boson for lepton pair
  int i1 = -1;
  int i2 = -1;
  for(size_t i = 0; i < particles.size(); ++i){
    int idx = 1 << i;
    if(isLepton(particles[i])){
      if(i1 == -1)
        i1 = idx;
      else
        i2 = idx;
    }
  }

  if(i1 != -1 and i2 != -1)
    internal_cuts.smin[i1|i2] = cuts.smin;

  // internal ptmin cut
  for(size_t i = 0; i < particles.size(); ++i){
    if(std::abs(particles[i]) <=5 or (particles[i] == 21 or particles[i] == 22))
      internal_cuts.ptmin[1<<i] = cuts.ptmin;
    else
      internal_cuts.ptmin[1<<i] = 0.;
  }

  // internal etamax cut
  for(size_t i = 0; i < particles.size(); ++i)
    internal_cuts.etamax[1<<i] = cuts.etamax;

  return internal_cuts;

}

Apes::Apes(const Process& proc, const Settings& s){
  // init apes model
  apes::Model model(combine);
  set_model_masses(model);

  // set private variables
  e_cms = s.e_cms;
  _flux_factor = 1.0 / (2 * e_cms * e_cms);

  // create vector of particles we need for the apes init
  // TODO: we can probable use a reference to the proc particle container
  std::vector<int> particles;
  for(int i{0}; i<proc.n_ptcl(); ++i)
    particles.push_back(proc.particle_all_outgoing(i));

  // init apes internal generation cuts
  // TODO we should take this from internal cuts
  detail::apes_cuts cts {0.4,66.*66.,30.,99.};
  auto apes_cuts = init_cuts(cts,particles,model);

  // init apes settings
  // TODO: make this read in
  detail::apes_settings settings;

  // Construct channels, last number is the number of s-channels
  // TODO: make number of s-channels a read-in parameter
  auto mappings = apes::ConstructChannels(s.e_cms, particles, model,
                                          apes_cuts, settings.num_s_channels);

  apes::Random::Instance().Seed(4);
  // Setup integrator
  //apess::Integrand<apes::FourVector> integrand;
  for(auto &mapping : mappings) {
    apes::Channel<apes::FourVector> channel;
    channel.mapping = std::move(mapping);
    // Initializer takes the number of integration dimensions
    // and the number of bins for vegas to start with
    apes::AdaptiveMap map(channel.mapping -> NDims(), settings.num_vegas_bins);
    // Initializer takes adaptive map and settings (found in struct VegasParams)
    channel.integrator = apes::Vegas(map, apes::VegasParams{});
    integrand.AddChannel(std::move(channel));
  }

  //integrator.MultiChannel(integrand.NDims(), integrand.NChannels(), {});
  integrator = apes::MultiChannel (integrand.NDims(), integrand.NChannels(), {});

  // this needs to be synchronized with the internal variables
  // auto& params = integrator.Parameters();
  // params.ncalls = 50000;
  // params.niterations = 10;
  // params.refine_size = 1;

}

void Apes::fill_momenta(Event_data& evt) const {
  // container to store points
  const size_t n = evt.n_ptcl();

  std::vector<apes::FourVector> point(n);
  int failed{0};
  for (int i {0}; i < evt.batch_size(); ++i) {
    // generate Apes point
    while (true) {
      integrator.GeneratePoint(integrand, point);

      // need these two to make sure the apes point is valid
      // TODO: need to figure out why apes is creating too large momenta
      if(std::isnan(point[0][0])) continue;
      if(std::abs(point[0][0]) > 7000) {
        ++failed;
        continue;
      }

      // fill point into data structure
      for (size_t p{0}; p < n; ++p){
        evt.e(i,p) = point[p][0];
        evt.px(i,p) = point[p][1];
        evt.py(i,p) = point[p][2];
        evt.pz(i,p) = point[p][3];
      }
      evt.x1(i) = std::abs(point[0][0] / (e_cms / 2));
      evt.x2(i) = std::abs(point[1][0] / (e_cms / 2));
      break;
    }
  }

}

void Apes::update_weights(Event_data& evt) const {
  const size_t n = evt.n_ptcl();
  std::vector<apes::FourVector> point(n);
  for (int i {0}; i < evt.batch_size(); ++i) {
    if(evt.w(i) == 0) continue;;

    // fill point into data structure
    for (size_t p{0}; p < n; ++p){
      point[p][0] = evt.e(i,p);
      point[p][1] = evt.px(i,p);
      point[p][2] = evt.py(i,p);
      point[p][3] = evt.pz(i,p);
    }
    double wgt = integrator.GenerateWeight(integrand, point, -1);
    evt.w(i) = wgt;
  }

}

void Apes::optimize(){
  return;
}

void Apes::add_train_data(){
  return;
}


#else
#endif
