#include "hepmc3_writer.h"
#include "event_handle.h"
#include "flavour_process.h"
#include "pdf_and_alpha_s.h"
#include "process.h"
#include "utilities.h"

#include "HepMC3/GenParticle.h"
#include "HepMC3/GenVertex.h"

enum class Hepmc3_particle_status {
  undefined = 0,
  undecayed_physical = 1,
  decayed_physical = 2,
  documentation = 3, // Often used for hard process in/out particles
  incoming_beam = 4
};

using namespace HepMC3;

Hepmc3_writer::Hepmc3_writer(const std::string& _filepath, const Settings& s)
    : e_cms {s.e_cms},
      filepath {path_with_rank_info(_filepath)}
{
}

Hepmc3_writer::Hepmc3_writer(std::ostream& _stream, const Settings& s)
    : e_cms {s.e_cms},
      stream {&_stream}
{
}

void Hepmc3_writer::initialise(const Process& proc,
                               const Pdf_and_alpha_s& pdf_and_alphas)
{
  assert(stream != nullptr || !filepath.empty());
  if (stream != nullptr) {
    initialise_ascii_writer(*stream);
  }
  else if (!filepath.empty()) {
    if (case_insensitive_ends_with(filepath, ".gz")) {
      zstream = std::unique_ptr<std::ostream>(new zstr::ofstream(filepath));
      initialise_ascii_writer(*zstream);
    }
    else {
      initialise_ascii_writer(filepath);
    }
  }
  initialised = true;

  // determine beam particles via a heuristic approach
  const int n_procs {proc.n_procs()};
  std::array<int, 2> beams {NO_PTCL, NO_PTCL};
  if (pdf_and_alphas.pdf_enabled()) {
    // PDF use is enabled, for now we assume that this means that we are doing
    // proton-proton collisions
    beams[0] = 2212;
    beams[1] = 2212;
  }
  else if (n_procs == 1) {
    // no PDF is used, but there is only a single process, so let's use its
    // initial-state particles as pure partonic beams in this case
    beams[0] = proc[0][0];
    beams[1] = proc[0][1];
  }

  // create HepMC beam particles, which will be added to each event during
  // event write-out
  for (int p {0}; p < 2; p++) {
    if (beams[p] != NO_PTCL) {
      FourVector hepmc3_mom {0.0, 0.0, ((p == 0) ? -1.0 : 1.0) * e_cms / 2.0,
                             e_cms / 2.0};
      GenParticlePtr ptcl {std::make_shared<GenParticle>(
          hepmc3_mom, beams[p],
          static_cast<int>(Hepmc3_particle_status::incoming_beam))};
      beam_particles[p] = ptcl;
    }
  }

  // create PDF info
  gen_pdf_info = std::make_shared<HepMC3::GenPdfInfo>();
  for (int p {0}; p < 2; ++p) {
    gen_pdf_info->pdf_id[p] = pdf_and_alphas.lhapdf_id();
  }
}

void Hepmc3_writer::finalise()
{
  ascii_writer.reset();
  gen_run_info.reset();
}

void Hepmc3_writer::write_n(const Event_data& evt, int n,
                            const MC_result& mc_result, int n_nonzero,
                            int n_trials,
                            const Flavour_process& flav_proc)
{
  assert(initialised);
  const int batch_size {evt.batch_size()};
  for (int i {0}, i_nonzero {mc_result.n_nonzero - n_nonzero}; i < n; ++i) {

    if (evt.w(i) == 0.0)
      continue;

    GenEvent gen_evt {gen_run_info, Units::GEV, Units::MM};
    gen_evt.set_event_number(n_written);

    // The first (non-zero) event absorbs reports via its "trials" the number
    // of events that have been zero, all other will just set "trials" to 1.
    const auto n_evt_trials {(i_nonzero == mc_result.n_nonzero - n_nonzero)
                                 ? 1 + n_trials - n_nonzero
                                 : 1};

    gen_evt.weights() = {evt.w(i) * evt.me2(i), static_cast<double>(n_evt_trials)};

    GenVertexPtr gen_vertex = std::make_shared<GenVertex>();
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      FourVector hepmc3_mom {evt.px(i, p), evt.py(i, p), evt.pz(i, p),
                             evt.e(i, p)};

      Ptcl_num ptcl_num {flav_proc.unmapped_ptcl(evt.flav_channel(i), p)};
      if (evt.e(i, p) < 0.0) {
        hepmc3_mom *= -1.0;
      }
      GenParticlePtr ptcl {std::make_shared<GenParticle>(
          hepmc3_mom, ptcl_num,
          static_cast<int>(Hepmc3_particle_status::undecayed_physical))};
      if (evt.e(i, p) < 0.0)
        gen_vertex->add_particle_in(ptcl);
      else
        gen_vertex->add_particle_out(ptcl);
    }
    gen_evt.add_vertex(gen_vertex);

    if (i == batch_size - 1) {
      std::shared_ptr<GenCrossSection> cross_section =
          std::make_shared<GenCrossSection>();
      // note that we fill xs, err = -1.0 for auxiliary weights
      cross_section->set_cross_section(
          std::vector<double>{mc_result.mean(), -1.0},
          std::vector<double>{mc_result.stddev(), -1.0},
          mc_result.n_trials, mc_result.n_nonzero);
      gen_evt.add_attribute("GenCrossSection", cross_section);
    }

    for (auto& beam_particle : beam_particles) {
      gen_evt.add_beam_particle(beam_particle);
    }

    if (!beam_particles.empty()) {
      for (int p {0}; p < 2; ++p) {
        gen_pdf_info->parton_id[p] =
            flav_proc.unmapped_ptcl(evt.flav_channel(i), p);
        // TODO: fill xf fields with actual value of x * f(x)
        gen_pdf_info->xf[p] = -1.0;
      }
      gen_pdf_info->x[0] = evt.x1(i);
      gen_pdf_info->x[1] = evt.x2(i);
      gen_pdf_info->scale = evt.mu2(i);
      gen_evt.set_pdf_info(gen_pdf_info);
    }

    ascii_writer->write_event(gen_evt);

    i_nonzero++;
    n_written++;
  }
}
