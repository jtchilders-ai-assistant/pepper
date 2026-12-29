// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "sm.h"

#include "settings.h"
#include "utilities.h"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>

bool sm_properties::instanceFlag = false;
sm_properties* sm_properties::single = NULL;

Electroweak_scheme to_electroweak_scheme(const std::string& s)
{
  if (case_insensitive_equal(s, "none")           // Pepper name
      || case_insensitive_equal(s, "UserDefined") // short Sherpa v3 name
      || case_insensitive_equal(s, "0")           // Sherpa v3 ID
  )
    return Electroweak_scheme::none;
  if (case_insensitive_equal(s, "G_mu")           // long name
      || case_insensitive_equal(s, "Gmu")         // Sherpa v3 name
      || case_insensitive_equal(s, "3")           // Sherpa v2/v3 ID
  )
    return Electroweak_scheme::gmu;
  if (case_insensitive_equal(s, "alpha_QED-m_Z-sin_theta_W") // long name
      || case_insensitive_equal(s, "alphamZsW")   // Sherpa v3 name
      || case_insensitive_equal(s, "4")           // Sherpa v3 ID
      || case_insensitive_equal(s, "22")          // Sherpa v2/OpenLoops ID
  )
    return Electroweak_scheme::alpha_mz_sinthetaw;
  throw std::invalid_argument {"Unknown EW scheme name: \"" + s + "\""};
}

std::string to_string(Electroweak_scheme s)
{
  switch (s) {
  case Electroweak_scheme::none:
    return "none";
  case Electroweak_scheme::gmu:
    return "G_mu";
  case Electroweak_scheme::alpha_mz_sinthetaw:
    return "alpha_QED-m_Z-sin_theta_W";
  }
  assert(false);
  return "unknown";
}

Gmu_cms_alpha_qed_convention
to_gmu_cms_alpha_qed_convention(const std::string& s)
{
  if (case_insensitive_begins_with(s, "abs"))
    return Gmu_cms_alpha_qed_convention::abs;
  if (case_insensitive_equal(s, "sherpa2") ||
      case_insensitive_equal(s, "sherpa 2"))
    return Gmu_cms_alpha_qed_convention::sherpa2;
  throw std::invalid_argument {
    "Unknown Gmu CMS alpha_QED convention: \"" + s + "\""};
}

std::string to_string(Gmu_cms_alpha_qed_convention s)
{
  switch (s) {
  case Gmu_cms_alpha_qed_convention::abs:
    return "absolute value";
  case Gmu_cms_alpha_qed_convention::sherpa2:
    return "Sherpa 2";
  }
  assert(false);
  return "unknown";
}

void sm_properties::configure(const Settings& s)
{
  // configure model parameters based on settings input

  // enable/disable particles
  for (const auto& [ptcl, active] : s.sm_params.active_particles) {
    // at the moment we can only disable the Z
    // in the future, we might want to extend the logic
    if (ptcl == Z)
      set_active(Z, active);
    else
      throw std::invalid_argument {"Only the Z boson can be disabled"};
  }

  // Set particle masses and widths
  // NOTE: this should be done before the couplings are read and updated,
  // since, depending on the scheme, the EW masses are used to determine
  // the EW couplings
  for (const auto& [ptcl, mass] : s.sm_params.masses)
    set_mass(ptcl, mass);

  for (const auto& [ptcl, width] : s.sm_params.decay_widths)
    set_width(ptcl, width);

  // The following quantities are determined below depending on the EW scheme.
  double alpha_QED {s.sm_params.alpha_em};
  C sin2_theta_w {s.sm_params.sin2_theta_w};
  C cos2_theta_w {1.0 - sin2_theta_w};
  double w_mass {hmass(W)};
  double w_width {hwidth(W)};

  switch (s.sm_params.ew_scheme) {

  case Electroweak_scheme::none: {
    // Explicit scheme, which corresponds to Sherpa's "UserDefined" scheme

    INFO("EW scheme: none (no derived parameters)");

    break;
  }

  case Electroweak_scheme::gmu: {
    // Standard G_mu scheme, which corresponds to Sherpa's "Gmu" scheme
    // with WIDTH_SCHEME="CMS" (i.e. complex mass scheme)
    // and GMU_CMS_AQED_CONVENTION=4

    // The Fermi constant G_F, and the V masses and decay widths
    // are given explicitly.
    INFO("EW scheme: G_mu with complex mass scheme");
    INFO("Input parameters: Fermi constant G_F, V boson masses, "
         "and decay widths");
    INFO("Derived parameters: alpha_QED, Weinberg angle, and theta_W");

    const C muW2 {hmass(W) * hmass(W), -hwidth(W) * hmass(W)};
    const C muZ2 {hmass(Z) * hmass(Z), -hwidth(Z) * hmass(Z)};

    cos2_theta_w = muW2 / muZ2;
    sin2_theta_w = 1.0 - cos2_theta_w;

    switch (s.sm_params.gmu_cms_alpha_qed_convention) {
    case Gmu_cms_alpha_qed_convention::abs:
      // The following choice for the QED coupling
      // corresponds to Eq. (5.59) arXiv:1804.10017,
      // and to the Sherpa 3 default choice (GMU_CMS_AQED_CONVENTION = 0).
      alpha_QED = (PEPPER_SQRT2 * s.sm_params.GF / PEPPER_PI *
                   abs(muW2 * sin2_theta_w));
      break;
    case Gmu_cms_alpha_qed_convention::sherpa2:
      // The following choice for the QED coupling corresponds
      // to the Sherpa 2 choice of simply using the real input masses.
      alpha_QED = PEPPER_SQRT2 * s.sm_params.GF * PEPPER_1_PI * hmass(W) *
                  hmass(W) *
                  (1 - (hmass(W) / hmass(Z)) * (hmass(W) / hmass(Z)));
      break;
    default:
      assert(false);
      break;
    }

    break;
  }

  case Electroweak_scheme::alpha_mz_sinthetaw: {
    // alpha(mZ)-mZ-sin(theta_W) scheme, which corresponds
    // to Sherpa's "alphamZsW" scheme ("22" in Sherpa 2)
    // with WIDTH_SCHEME="CMS" (i.e. complex mass scheme).

    // alpha_QED, sin2(theta_W), and the Z mass and decay width
    // are given explicitly.
    INFO("EW scheme: alpha_QED-m_Z-sin(theta_W) with complex mass scheme");
    INFO("Input parameters: alpha_QED, Weinberg angle theta_W, and Z boson "
         "mass and decay width");
    INFO("Derived parameters: W mass and decay width");

    const C muZ2 {hmass(Z) * hmass(Z), -hwidth(Z) * hmass(Z)};
    const C muW2 {muZ2 * cos2_theta_w};
    w_mass = std::sqrt(muW2.real());
    w_width = -muW2.imag() / w_mass;

    break;
  }

  default: {
    assert(false);
    break;
  }
  }

  INFO(" -> alpha_QED = ", alpha_QED);
  INFO(" -> sin2_theta_W = ", sin2_theta_w);
  INFO(" -> cos2_theta_W = ", cos2_theta_w);

  // Calculate derived quantities
  const double _g = alpha_to_g(alpha_QED);
  const C _g_right = 1.0 / sqrt(cos2_theta_w) * sqrt(sin2_theta_w) * _g;
  const C _g_left_1 = -1.0 / sqrt(cos2_theta_w) * sqrt(sin2_theta_w) * _g;
  const C _g_left_2 = 1.0 / (sqrt(cos2_theta_w) * sqrt(sin2_theta_w)) * _g;
  const C _g_wff = PEPPER_SQRT1_2 / sqrt(sin2_theta_w) * _g;

  set_alpha_em(alpha_QED);
  set_sin2_theta_w(sin2_theta_w);
  set_cos2_theta_w(cos2_theta_w);
  set_g_em(_g);
  set_g_right(_g_right);
  set_g_left_1(_g_left_1);
  set_g_left_2(_g_left_2);
  set_g_wff(_g_wff);
  set_stripped_g_right(_g_right / _g);
  set_stripped_g_left_1(_g_left_1 / _g);
  set_stripped_g_left_2(_g_left_2 / _g);
  set_stripped_g_wff(_g_wff / _g);
  set_mass(W, w_mass);
  set_width(W, w_width);
}

namespace {

constexpr int SM_ARRAY_SIZE {LAST_PTCL + 1};

#if PEPPER_HAS_NATIVE_SYCL
template <typename T>
using Sm_buffer = pepper::sycl_engine::DualBuffer1D<T>;
#else
// Host-only fallback for non-SYCL builds. The native-SYCL mission path uses
// DualBuffer1D above; keeping a plain host allocation here preserves the
// original serial/CPU behaviour without reintroducing an execution-space
// dependency.
template <typename T>
class Sm_buffer {
public:
  explicit Sm_buffer(std::size_t n) : size_(n), data_(new T[n]()) {}
  T* host_data() const { return data_.get(); }
  T* device_data() const { return data_.get(); }
  pepper::sycl_engine::HostView1D<T> host_view() const
  {
    return {data_.get(), size_};
  }
  pepper::sycl_engine::DeviceView1D<T> device_view() const
  {
    return {data_.get(), size_};
  }
  void sync_h2d() {}
  std::size_t size_ {0};

private:
  std::unique_ptr<T[]> data_;
};
#endif

struct Sm_storage {
  Sm_buffer<bool> active;
  Sm_buffer<double> masses;
  Sm_buffer<double> widths;
  Sm_buffer<double> charges;
  Sm_buffer<C> ew_couplings;

  Sm_storage()
      : active(SM_ARRAY_SIZE),
        masses(SM_ARRAY_SIZE),
        widths(SM_ARRAY_SIZE),
        charges(SM_ARRAY_SIZE),
        ew_couplings(SM_ARRAY_SIZE)
  {
    bool* h_active = active.host_data();
    for (int i {0}; i < SM_ARRAY_SIZE; ++i)
      h_active[i] = true;

    double* h_masses = masses.host_data();
    h_masses[TOP_QUARK] = 173.21;
    h_masses[Z] = 91.1876;
    h_masses[W] = 80.379;

    // NOTE: This choice for the top quark has been made for testing purposes,
    // where top quarks appear as external states. Reconsider if this makes
    // sense as a default.
    double* h_widths = widths.host_data();
    h_widths[TOP_QUARK] = 0.0;
    h_widths[Z] = 2.4952;
    h_widths[W] = 2.085;

    double* h_charges = charges.host_data();
    h_charges[DOWN_QUARK] = -1.0 / 3.0;
    h_charges[UP_QUARK] = 2.0 / 3.0;
    h_charges[STRANGE_QUARK] = -1.0 / 3.0;
    h_charges[CHARM_QUARK] = 2.0 / 3.0;
    h_charges[BOTTOM_QUARK] = -1.0 / 3.0;
    h_charges[TOP_QUARK] = 2.0 / 3.0;
    h_charges[ELECTRON] = -1.0;
    h_charges[MUON] = -1.0;
    h_charges[TAUON] = -1.0;
    h_charges[W] = 1.0;

    C* h_couplings = ew_couplings.host_data();
    const double alpha_em {1.0 / 128.802223295};
    const double g_em {sqrt(4.0 * PEPPER_PI * alpha_em)};
    const double sin2_theta_w {0.23155};
    const double cos2_theta_w {1.0 - 0.23155};

    // Neutral EW vertices
    const double g_right {1.0 / sqrt(cos2_theta_w) * sqrt(sin2_theta_w) * g_em};
    const double g_left_1 {-1.0 / sqrt(cos2_theta_w) * sqrt(sin2_theta_w) * g_em};
    const double g_left_2 {1.0 / (sqrt(cos2_theta_w) * sqrt(sin2_theta_w)) * g_em};

    // Charged EW vertices
    const double g_wff {PEPPER_SQRT1_2 / sqrt(sin2_theta_w) * g_em};

    h_couplings[0] = alpha_em;
    h_couplings[1] = g_em;
    h_couplings[2] = sin2_theta_w;
    h_couplings[3] = cos2_theta_w;
    h_couplings[4] = g_right;
    h_couplings[5] = g_left_1;
    h_couplings[6] = g_left_2;
    h_couplings[7] = g_wff;

    h_couplings[8] = g_right / g_em;
    h_couplings[9] = g_left_1 / g_em;
    h_couplings[10] = g_left_2 / g_em;
    h_couplings[11] = g_wff / g_em;

    active.sync_h2d();
    masses.sync_h2d();
    widths.sync_h2d();
    charges.sync_h2d();
    ew_couplings.sync_h2d();
  }
};

Sm_storage& sm_storage_instance()
{
  static Sm_storage storage;
  return storage;
}

} // namespace

sm_properties::sm_properties()
    : ACTIVE_PARTICLES(sm_storage_instance().active.device_view()),
      MASSES(sm_storage_instance().masses.device_view()),
      WIDTHS(sm_storage_instance().widths.device_view()),
      CHARGES(sm_storage_instance().charges.device_view()),
      EW_COUPLINGS(sm_storage_instance().ew_couplings.device_view()),
      H_ACTIVE_PARTICLES(sm_storage_instance().active.host_view()),
      H_MASSES(sm_storage_instance().masses.host_view()),
      H_WIDTHS(sm_storage_instance().widths.host_view()),
      H_CHARGES(sm_storage_instance().charges.host_view()),
      H_EW_COUPLINGS(sm_storage_instance().ew_couplings.host_view())
{}

void sm_properties::sync_active_particles()
{
  sm_storage_instance().active.sync_h2d();
}
void sm_properties::sync_masses() { sm_storage_instance().masses.sync_h2d(); }
void sm_properties::sync_widths() { sm_storage_instance().widths.sync_h2d(); }
void sm_properties::sync_charges() { sm_storage_instance().charges.sync_h2d(); }
void sm_properties::sync_ew_couplings()
{
  sm_storage_instance().ew_couplings.sync_h2d();
}

bool sm_properties::hactive_particle(Ptcl_num p) const
{
  return H_ACTIVE_PARTICLES[std::abs(p)];
}
double sm_properties::hmass(Ptcl_num p) const { return H_MASSES[std::abs(p)]; }
double sm_properties::hwidth(Ptcl_num p) const { return H_WIDTHS[std::abs(p)]; }
double sm_properties::hcharge(Ptcl_num p) const
{
  if (p < 0)
    return -H_CHARGES[-p];
  else
    return H_CHARGES[p];
}

double sm_properties::halpha_em() const { return H_EW_COUPLINGS[0].real(); }
double sm_properties::hg_em() const { return H_EW_COUPLINGS[1].real(); }
C sm_properties::hsin2_theta_w() const { return H_EW_COUPLINGS[2]; }
C sm_properties::hcos2_theta_w() const { return H_EW_COUPLINGS[3]; }
C sm_properties::hg_right() const { return H_EW_COUPLINGS[4]; }
C sm_properties::hg_left_1() const { return H_EW_COUPLINGS[5]; }
C sm_properties::hg_left_2() const { return H_EW_COUPLINGS[6]; }

std::vector<Ptcl_num> possible_mothers(Ptcl_num j, Ptcl_num k) noexcept
{
  if ((j == GLUON && is_ew_gauge_boson(k)) ||
      (is_ew_gauge_boson(j) && k == GLUON))
    return {};
  if (j == GLUON && k == GLUON)
    return {GLUON};
  if ((j == ELECTRON && k == -ELECTRON) || (j == -ELECTRON && k == ELECTRON))
    return {PHOTON, Z};
  if ((j == ELECTRON && k == -ELECTRON_NEUTRINO)
      || (j == -ELECTRON_NEUTRINO && k == ELECTRON))
    return {-W};
  if ((j == -ELECTRON && k == ELECTRON_NEUTRINO)
      || (j == ELECTRON_NEUTRINO && k == -ELECTRON))
    return {W};
  if (j == -k)
    return {GLUON};
  if (j != k) {
    if (j == GLUON || j == Z) {
      return {k};
    }
    if (k == GLUON || k == Z) {
      return {j};
    }
  }
  return {};
}

bool is_antiparticle(Ptcl_num p) noexcept
{
  if (p == W)
    return false;
  if (is_boson(p))
    return true;
  return (p < 0);
}

bool is_colour_charged(Ptcl_num p) noexcept
{
  if (p == GLUON)
    return true;
  if (is_quark(p))
    return true;
  return false;
}

double n_colour_states(Ptcl_num p) noexcept
{
  if (p == GLUON)
    return QCD_NC * QCD_NC - 1.0;
  if (is_quark(p))
    return QCD_NC;
  return 1.0;
}

double spin(Ptcl_num p) noexcept
{
  if (is_fermion(p))
    return 0.5;
  return 1.0;
}

Ptcl_num particle_from_string(const std::string& s)
{
  size_t scan_position {0};
  Ptcl_num p {NO_PTCL};

  // Scan first letter(s) to determine the particle type/class.
  switch (s[0]) {
  case 'g':
    return GLUON;
    break;
  case 'w':
    return W;
    scan_position = 1;
    break;
  case 'z':
    return Z;
    break;
  case 'd':
    p = DOWN_QUARK;
    scan_position = 1;
    break;
  case 'u':
    p = UP_QUARK;
    scan_position = 1;
    break;
  case 's':
    p = STRANGE_QUARK;
    scan_position = 1;
    break;
  case 'c':
    p = CHARM_QUARK;
    scan_position = 1;
    break;
  case 'b':
    p = BOTTOM_QUARK;
    scan_position = 1;
    break;
  case 't':
    if (s.size() >= 3 && s[1] == 'a' && s[2] == 'u') {
      p = TAUON;
      scan_position = 3;
    }
    else {
      p = TOP_QUARK;
      scan_position = 1;
    }
    break;
  case 'e':
    p = ELECTRON;
    scan_position = 1;
    break;
  case 'v':
    p = ELECTRON_NEUTRINO;
    scan_position = 1;
    break;
  case 'n':
    p = ELECTRON_NEUTRINO;
    scan_position = 2;
    break;
  case 'm':
    p = MUON;
    scan_position = 2;
    break;
  default:
    std::cout << "Error parsing first particle letter '" << s[0] << "'\n";
    std::exit(1);
  }

  // For neutrinos, we need another letter, to narrow down the exact flavour.
  if (s.size() > scan_position) {
    if (p == ELECTRON_NEUTRINO) {
      switch (s[scan_position]) {
      case 'e':
        p = ELECTRON_NEUTRINO;
        break;
      case 'm':
        p = MUON_NEUTRINO;
        break;
      case 't':
        p = TAU_NEUTRINO;
        break;
      default:
        std::cout << "Error parsing neutrino modifier '" << s[scan_position]
                  << "'\n";
        std::exit(1);
      }
      scan_position++;
    }
  }

  // Finally, scan another letter (if present) to determine if it's an
  // anti-particle.
  if (s.size() > scan_position) {
    switch (s[scan_position]) {
    case '*':
    case 'b':
      if (p == W)
        p = -W;
      else
        p = antiparticle(p);
      break;
    case '+':
      if (p != W)
        p = antiparticle(p);
      break;
    case '-':
      if (p == W)
        p = -W;
      break;
    default:
      std::cout << "Error parsing modifier '" << s[scan_position] << "'\n";
      std::exit(1);
    }
  }
  return p;
}

std::string string_from_particle(Ptcl_num i)
{
  std::string s;
  switch (std::abs(i)) {
  case GLUON:
    s = "g";
    break;
  case DOWN_QUARK:
    s = "d";
    break;
  case UP_QUARK:
    s = "u";
    break;
  case STRANGE_QUARK:
    s = "s";
    break;
  case CHARM_QUARK:
    s = "c";
    break;
  case BOTTOM_QUARK:
    s = "b";
    break;
  case TOP_QUARK:
    s = "t";
    break;
  case ELECTRON:
    s = "e";
    break;
  case ELECTRON_NEUTRINO:
    s = "ve";
    break;
  case MUON_NEUTRINO:
    s = "vmu";
    break;
  case TAU_NEUTRINO:
    s = "vtau";
    break;
  case MUON:
    s = "mu";
    break;
  case TAUON:
    s = "tau";
    break;
  case Z:
    return "Z";
  case W:
    return "W";
  default:
    std::cout << "Error parsing particle integer '" << i << "'\n";
    std::exit(1);
  }
  if (i < 0) {
    const double _charge = sm_properties::getInstance().hcharge(i);
    if (_charge == 1.0)
      s += "+";
    else if (_charge == -1.0)
      s += "-";
    else
      s += "b";
  }
  return s;
}

std::string particles_to_process_spec_n(const std::vector<Ptcl_num>& particles,
                                        int n)
{
  std::stringstream s;
  for (int i {0}; i < n; ++i) {
    s << string_from_particle(particles[i]);
    if (i == n - 1)
      break;
    if (i == 1)
      s << " -> ";
    else
      s << ' ';
  }
  return s.str();
}

std::vector<Ptcl_num> process_spec_to_particles(std::string spec)
{
  // The user can use double underscores instead of an arrow.
  replace_all(spec, "__", " -> ");

  // The user can use underscores or whitespace between tokens.
  replace_all(spec, "_", " ");

  // Extract tokens from the process string.
  std::istringstream process_iss {spec};
  std::vector<std::string> proc_tokens {
      std::istream_iterator<std::string> {process_iss},
      std::istream_iterator<std::string> {}};
  proc_tokens.erase(std::find(proc_tokens.begin(), proc_tokens.end(), "->"));

  // Translate into particle IDs.
  std::vector<Ptcl_num> particles;
  particles.reserve(proc_tokens.size());
  std::transform(
      proc_tokens.begin(), proc_tokens.end(), std::back_inserter(particles),
      [](const std::string& s) -> Ptcl_num { return particle_from_string(s); });
  return particles;
}
