#include "hepmc3_writer.h"
#include "event_data.h"
#include "fill_leading_colour_information.h"
#include "flavour_process.h"
#include "pdf_and_alpha_s.h"
#include "process.h"
#include "rng.h"
#include "utilities.h"

#include "HepMC3/GenParticle.h"
#include "HepMC3/GenVertex.h"
#include "HepMC3/LHEFAttributes.h"

enum class Hepmc3_particle_status {
  undefined = 0,
  undecayed_physical = 1,
  decayed_physical = 2,
  documentation = 3,
  incoming_beam = 4
};
// According to the HepMC3 manual, the "documentation" status is "[o]ften
// used to indicate in/out particles [of the] hard process". We follow this
// convention for the in particles. For the out particles, we use
// "undecayed_physical", as we do not yet support decays in Pepper. Moreover,
// the numbers 11-200 are reserved for generator-dependent usage, but for now we
// have no need for additional status codes.

enum class Lhef_particle_status {
  incoming = -1,
  outgoing = 1,
  intermediate_space_like_propagator_with_preserved_x_and_q2 = -2,
  intermediate_resonance_with_preserved_mass = 2,
  intermediate_resonance_for_documentation_only = 3,
  incoming_beam = -9
};
// SPINUP = 9 denotes unknown/unpolarized spin, see hep-ph/0109068
constexpr double lhef_spin_unknown_or_unpolarized {9.0};

using namespace HepMC3;

Hepmc3_writer::Hepmc3_writer(const std::string& _filepath, const Settings& s,
                             const SM_parameters& sm)
    : unweighting_disabled {s.unweighting_disabled},
      lhef_enabled {s.lhef_event_output_enabled},
      leading_colour_flow_output_enabled {s.leading_colour_flow_output_enabled},
      e_cms {s.e_cms},
      ew_alpha {sm.ew.alpha()},
      filepath {path_with_rank_info(_filepath)}
{
}

Hepmc3_writer::Hepmc3_writer(std::ostream& _stream, const Settings& s,
                             const SM_parameters& sm)
    : unweighting_disabled {s.unweighting_disabled},
      lhef_enabled {s.lhef_event_output_enabled},
      leading_colour_flow_output_enabled {s.leading_colour_flow_output_enabled},
      e_cms {s.e_cms},
      ew_alpha {sm.ew.alpha()},
      stream {&_stream}
{
}

void Hepmc3_writer::initialise(const Process& proc,
                               const Pdf_and_alpha_s& pdf_and_alphas)
{
  colours.resize(proc.n_ptcl());
  anticolours.resize(proc.n_ptcl());

  assert(stream != nullptr || !filepath.empty());
  if (stream != nullptr) {
    if (lhef_enabled)
      initialise_lhef_writer(*stream);
    else
      initialise_ascii_writer(*stream);
  }
  else if (!filepath.empty()) {
    if (case_insensitive_ends_with(filepath, ".gz")) {
      zstream = std::unique_ptr<std::ostream>(new zstr::ofstream(filepath));
      if (case_insensitive_ends_with(filepath, "hepmc3.gz"))
        initialise_ascii_writer(*zstream);
      else
        initialise_lhef_writer(*zstream);
    }
    else {
      if (case_insensitive_ends_with(filepath, "hepmc3"))
        initialise_ascii_writer(filepath);
      else
        initialise_lhef_writer(filepath);
    }
  }
  initialised = true;

  // determine beam particles via a heuristic approach
  if (pdf_and_alphas.pdf_enabled()) {
    // PDF use is enabled, for now we assume that this means that we are doing
    // proton-proton collisions
    beams[0] = 2212;
    beams[1] = 2212;
  }
  else if (proc.n_procs() == 1) {
    // no PDF is used, but there is only a single process, so let's use its
    // initial-state particles as pure partonic beams in this case
    beams[0] = proc[0][0];
    beams[1] = proc[0][1];
  }

  if (ascii_writer) {
    // create PDF info
    gen_pdf_info = std::make_shared<HepMC3::GenPdfInfo>();
    for (int p {0}; p < 2; ++p) {
      gen_pdf_info->pdf_id[p] = pdf_and_alphas.lhapdf_id();
    }
  }
  else {
    const int n_procs {proc.n_procs()};
    lhef_writer->heprup.IDBMUP = std::make_pair(beams[0], beams[1]);
    lhef_writer->heprup.EBMUP = std::make_pair(e_cms / 2.0, e_cms / 2.0);
    lhef_writer->heprup.PDFGUP = std::make_pair(0, 0);
    lhef_writer->heprup.PDFSUP =
        std::make_pair(pdf_and_alphas.lhapdf_id(), pdf_and_alphas.lhapdf_id());
    lhef_writer->heprup.IDWTUP = unweighting_disabled ? -1 : -3;
    lhef_writer->heprup.resize(n_procs);
    for (int i {0}; i < n_procs; i++) {
      lhef_writer->heprup.XSECUP[i] = proc.partial_results[i].mean();
      lhef_writer->heprup.XERRUP[i] = proc.partial_results[i].stddev();
      if (!unweighting_disabled)
        lhef_writer->heprup.XMAXUP[i] = proc.partial_max_weights[i];
    }
    lhef_writer->init();
  }
}

void Hepmc3_writer::finalise(const MC_result&)
{
  ascii_writer.reset();
  lhef_writer.reset();
  gen_run_info.reset();
}

void Hepmc3_writer::write_n(const Event_data& evt, int n,
                            const MC_result& mc_result, int n_nonzero,
                            int n_trials, const Process& proc, Rng& rng)
{
  assert(initialised);
  if (ascii_writer)
    ascii_write_n(evt, n, mc_result, n_nonzero, n_trials, proc, rng);
  else
    lhef_write_n(evt, n, mc_result, n_nonzero, n_trials, proc, rng);
}

void Hepmc3_writer::ascii_write_n(const Event_data& evt, int n,
                                  const MC_result& mc_result, int n_nonzero,
                                  int n_trials, const Process& proc, Rng& rng)
{
  const int batch_size {evt.batch_size()};
  long i_nonzero {static_cast<int>(mc_result.n_nonzero - n_nonzero)};
  for (int i {0}; i < n; ++i) {

    if (evt.w(i) == 0.0)
      continue;

    GenEvent gen_evt {gen_run_info, Units::GEV, Units::MM};
    gen_evt.set_event_number(n_written);

    // The first (non-zero) event absorbs reports via its "trials" the number
    // of events that have been zero, all other will just set "trials" to 1.
    const auto n_evt_trials {(i_nonzero == mc_result.n_nonzero - n_nonzero)
                                 ? 1 + n_trials - n_nonzero
                                 : 1};

    gen_evt.weights() = {evt.w(i) * evt.me2(i),
                         static_cast<double>(n_evt_trials)};

    // If there are beams, add them and their vertices (which will connect each
    // beam with their respective incoming parton of the hard scattering
    // vertex). NOTE: In HepMC3.2.6, it matters if the beams and beam vertices
    // are set up before or after the hard scattering below; the HepMC3 Asciiv3
    // reader seems to be sensitive on the ordering of the objects and crashes
    // if the beams are set up last.
    std::array<GenVertexPtr, 2> beam_vertices;
    for (int p {0}; p < 2; ++p) {
      if (beams[p] != NO_PTCL) {

        // create beam vertex
        beam_vertices[p] = std::make_shared<GenVertex>();

        // create beam particle and add it to the vertex
        FourVector hepmc3_mom {0.0, 0.0, ((p == 0) ? -1.0 : 1.0) * e_cms / 2.0,
                               e_cms / 2.0};
        GenParticlePtr beam_ptcl {std::make_shared<GenParticle>(
            hepmc3_mom, beams[p],
            static_cast<int>(Hepmc3_particle_status::incoming_beam))};

        // connect objects and add them to the event
        beam_vertices[p]->add_particle_in(beam_ptcl);
        gen_evt.add_vertex(beam_vertices[p]);

      }
    }

    if (leading_colour_flow_output_enabled) {
      fill_leading_colour_information(evt, i, proc, rng, colours, anticolours);
    }

    // Add a hard scattering (or "ME") vertex and its incoming and outgoing
    // particles; if there are beam vertices, we are also connect the incoming
    // particles to them.
    GenVertexPtr gen_me_vertex {std::make_shared<GenVertex>()};
    gen_evt.add_vertex(gen_me_vertex);
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      const bool is_incoming {p < 2};

      // create particle
      FourVector hepmc3_mom {evt.px(i, p), evt.py(i, p), evt.pz(i, p),
                             evt.e(i, p)};
      if (is_incoming) {
        hepmc3_mom *= -1.0;
      }
      Ptcl_num ptcl_num {proc.current_flavour_process().unmapped_ptcl(evt.flav_channel(i), p)};
      int status {static_cast<int>(
          (is_incoming) ? Hepmc3_particle_status::documentation
                        : Hepmc3_particle_status::undecayed_physical)};
      GenParticlePtr ptcl {
          std::make_shared<GenParticle>(hepmc3_mom, ptcl_num, status)};

      // add to the vertex or vertices
      if (is_incoming) {
        gen_me_vertex->add_particle_in(ptcl);
        if (beam_vertices[p])
          beam_vertices[p]->add_particle_out(ptcl);
      }
      else {
        gen_me_vertex->add_particle_out(ptcl);
      }
      if (leading_colour_flow_output_enabled) {
        int colour {colours[p]};
        int anticolour {anticolours[p]};
        if (is_incoming)
          std::swap(colour, anticolour);
        // NOTE: attributes should be set after adding the particles to the
        // event
        ptcl->add_attribute("flow1", std::make_shared<IntAttribute>(colour));
        ptcl->add_attribute("flow2",
                            std::make_shared<IntAttribute>(anticolour));
      }
    }

    // add current cross section
    if (i == batch_size - 1) {
      std::shared_ptr<GenCrossSection> cross_section =
          std::make_shared<GenCrossSection>();
      // note that we fill xs, err = -1.0 for auxiliary weights
      cross_section->set_cross_section(
          std::vector<double> {mc_result.mean(), -1.0},
          std::vector<double> {mc_result.stddev(), -1.0}, mc_result.n_trials,
          mc_result.n_nonzero);
      gen_evt.add_attribute("GenCrossSection", cross_section);
    }

    // add PDF information
    if (beams[0] != NO_PTCL) {
      for (int p {0}; p < 2; ++p) {
        gen_pdf_info->parton_id[p] =
            proc.current_flavour_process().unmapped_ptcl(evt.flav_channel(i), p);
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

void Hepmc3_writer::lhef_write_n(const Event_data& evt, int n,
                                 const MC_result& mc_result, int n_nonzero,
                                 int n_trials, const Process& proc, Rng& rng)
{
  long i_nonzero {static_cast<int>(mc_result.n_nonzero - n_nonzero)};
  for (int i {0}; i < n; ++i) {

    if (evt.w(i) == 0.0)
      continue;

    // The first (non-zero) event absorbs reports via its "trials" the number
    // of events that have been zero, all other will just set "trials" to 1.
    const auto n_evt_trials {(i_nonzero == mc_result.n_nonzero - n_nonzero)
      ? 1 + n_trials - n_nonzero
        : 1};
    lhef_writer->hepeup.ntries = n_evt_trials;

    lhef_writer->hepeup.resize(evt.n_ptcl());
    lhef_writer->hepeup.IDPRUP = evt.proc_idx;
    if (unweighting_disabled)
      lhef_writer->hepeup.XWGTUP = evt.w(i) * evt.me2(i);
    else
      lhef_writer->hepeup.XWGTUP = (evt.w(i) < 0.0) ? -1.0 : 1.0;
    lhef_writer->hepeup.SCALUP = std::sqrt(evt.mu2(i));
    lhef_writer->hepeup.AQEDUP = ew_alpha;
    lhef_writer->hepeup.AQCDUP = evt.alpha_s(i);

    if (leading_colour_flow_output_enabled) {
      fill_leading_colour_information(evt, i, proc, rng, colours, anticolours);
    }

    for (int p {0}; p < evt.n_ptcl(); ++p) {
      const bool is_incoming {p < 2};
      const Ptcl_num ptcl_num {proc.current_flavour_process().unmapped_ptcl(evt.flav_channel(i), p)};
      lhef_writer->hepeup.IDUP[p] = ptcl_num;
      int mother_p1 {0};
      int mother_p2 {0};
      Vec4 mom {evt.p(i, p)};
      Lhef_particle_status status {Lhef_particle_status::outgoing};
      if (is_incoming) {
        mom *= -1;
        status = Lhef_particle_status::incoming;
      }
      else {
        // outgoing particles have the incoming ones as mothers
        mother_p1 = 1;
        mother_p2 = 2;
      }
      lhef_writer->hepeup.ISTUP[p] = static_cast<int>(status);
      lhef_writer->hepeup.MOTHUP[p] = std::make_pair(mother_p1, mother_p2);
      lhef_writer->hepeup.PUP[p][0] = mom[1];
      lhef_writer->hepeup.PUP[p][1] = mom[2];
      lhef_writer->hepeup.PUP[p][2] = mom[3];
      lhef_writer->hepeup.PUP[p][3] = mom[0];
      lhef_writer->hepeup.PUP[p][4] = mass(ptcl_num);
      lhef_writer->hepeup.VTIMUP[p] = 0.0;
      lhef_writer->hepeup.SPINUP[p] = lhef_spin_unknown_or_unpolarized;
      if (leading_colour_flow_output_enabled) {
        int colour {colours[p]};
        int anticolour {anticolours[p]};
        if (is_incoming)
          std::swap(colour, anticolour);
        lhef_writer->hepeup.ICOLUP[p] = std::make_pair(colour, anticolour);
      }
    }

    lhef_writer->hepeup.heprup =  &(lhef_writer->heprup);
    lhef_writer->writeEvent();

    i_nonzero++;
    n_written++;
  }
}
