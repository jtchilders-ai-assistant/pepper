#include "src/sm.h"

#include <iostream>

std::vector<double> detail::make_masses()
{
  std::vector<double> masses(LAST_PTCL + 1, 0.0);
  masses[BOTTOM_QUARK] = 4.8;
  masses[TOP_QUARK] = 173.21;
  masses[Z] = 91.1876;
  push_masses_to_device();
  return masses;
}

#ifndef __CUDA_ARCH__
void push_masses_to_device() {};
#endif

std::vector<double> detail::make_widths()
{
  std::vector<double> widths(LAST_PTCL + 1, 0.0);
  // NOTE: This choice for the top quark has been made for testing purposes,
  // where top quarks appear as external states. Reconsider if this makes sense
  // as a default.
  widths[TOP_QUARK] = 0.0;
  widths[Z] = 2.4952;
  return widths;
}

std::vector<double> detail::make_charges()
{
  std::vector<double> charges(LAST_PTCL + 1, 0.0);
  charges[DOWN_QUARK]    = -1.0 / 3.0;
  charges[UP_QUARK]      =  2.0 / 3.0;
  charges[STRANGE_QUARK] = -1.0 / 3.0;
  charges[CHARM_QUARK]   =  2.0 / 3.0;
  charges[BOTTOM_QUARK]  = -1.0 / 3.0;
  charges[TOP_QUARK]     =  2.0 / 3.0;
  charges[ELECTRON]      = -1.0;
  charges[MUON]          = -1.0;
  charges[TAUON]         = -1.0;
  return charges;
}

Ptcl_num antiparticle(Ptcl_num p) noexcept
{
  if (is_boson(p))
    return p;
  return -p;
}

bool is_antiparticle(Ptcl_num p) noexcept
{
  if (is_boson(p))
    return true;
  return (p < 0);
}

bool is_quark(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= DOWN_QUARK && abs_p <= TOP_QUARK);
}

bool is_fermion(Ptcl_num p) noexcept
{
  return (is_lepton(p) || is_quark(p));
}

bool is_lepton(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= ELECTRON && abs_p <= TAU_NEUTRINO);
}

bool is_boson(Ptcl_num p) noexcept
{
  return (p == GLUON || p == PHOTON || p == Z);
}

bool is_neutral_gauge_boson(Ptcl_num p) noexcept
{
  return (p == PHOTON || p == Z);
}

double charge(Ptcl_num p) noexcept
{
  if (p < 0)
    return -CHARGES[-p];
  else
    return CHARGES[p];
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
  else if (is_quark(p))
    return QCD_NC;
  return 1.0;
}

Ptcl_num particle_from_string(const std::string& s)
{
  size_t scan_position {0};
  Ptcl_num p;

  // Scan first letter(s) to determine the particle type/class.
  switch (s[0]) {
  case 'g':
    return GLUON;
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
    abort();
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
        abort();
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
    case '+':
      p = antiparticle(p);
      break;
    case '-':
      break;
    default:
      std::cout << "Error parsing modifier '" << s[scan_position] << "'\n";
      abort();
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
    s = "nu_e";
    break;
  case MUON_NEUTRINO:
    s = "nu_mu";
    break;
  case TAU_NEUTRINO:
    s = "nu_tau";
    break;
  case MUON:
    s = "mu";
    break;
  case TAUON:
    s = "tau";
    break;
  default:
    std::cout << "Error parsing particle integer '" << i << "'\n";
    abort();
  }
  if (i < 0) {
    const double _charge = charge(i);
    if (_charge == 1.0)
      s += "+";
    else if (_charge == -1.0)
      s += "-";
    else
      s += "b";
  }
  return s;
}
