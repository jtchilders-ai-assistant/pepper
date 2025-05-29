// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_LHEH5_UTILS_H
#define PEPPER_LHEH5_UTILS_H

#include <iostream>
#include <string>
#include <vector>

namespace LHEH5 {

  /// @brief A helper struct representing a process
  struct ProcInfo {

    inline ProcInfo(int _pid, int _nplo, int _npnlo, double _unitwgt,double _xsec,double _err)
               : pid(_pid), nplo(_nplo), npnlo(_npnlo), unitwgt(_unitwgt), xsec(_xsec), err(_err) {}

    int pid, nplo, npnlo;

    double unitwgt, xsec, err;
  };

  /// @brief A streamer for ProcInfo
  std::ostream &operator<<(std::ostream& s, const ProcInfo& p) {
    return s << "[pid="   << p.pid       << ",nplo="  << p.nplo   << ",npnlo="
             << p.npnlo   << ",unitwgt=" << p.unitwgt << ",xsec=" << p.xsec
             << "]";
  }

  /// @brief A helper struct representing a particle
  struct Particle {

    inline Particle(int _id, int _st, int _mo1, int _mo2, int _cl1, int _cl2,
                    double _px, double _py, double _pz, double _e, double _m, int _sp)
              : id(_id), st(_st), mo1(_mo1), mo2(_mo2), cl1(_cl1), cl2(_cl2), sp(_sp),
                px(_px), py(_py), pz(_pz), e(_e), m(_m) { }

    int id, st, mo1, mo2, cl1, cl2, sp;

    double px, py, pz, e, m;
  };

  /// @brief A streamer for Particle
  std::ostream &operator<<(std::ostream& s, const Particle& p) {
    return s << "{id="  << p.id  << ",st="  << p.st  << ",mo=[" << p.mo1 << "," << p.mo2 << "]"
             << ",cl=[" << p.cl1 << ","     << p.cl2 << "]"
						 << ",p=("  << p.e   << ","     << p.px  << ","     << p.py  << "," << p.pz
             << ")}";
   }

  /// @brief A helper struct representing an Event (i.e. a list of Particles)
  struct Event: public std::vector<Particle> {

    inline Event(const ProcInfo& _pinfo, size_t _trials, const std::vector<double>& _wgts,
								 double _mur, double _muf, double _muq, double _aqed, double _aqcd)
               : pinfo(_pinfo), trials(_trials), weights(_wgts), mur(_mur), muf(_muf),
                 muq(_muq), aqed(_aqed), aqcd(_aqcd), ijt(-1), kt(-1), i(-1), j(-1),
                 k(-1), z1(0), z2(0), bbpsw(0), psw(0) { }

    inline void AddCTInfo(int _ijt, int _kt, int _i, int _j, int _k,
													double _z1, double _z2, double _bbw, double _w) {
      ijt = _ijt; kt = _kt; i = _i; j = _j; k = _k;
      z1  = _z1;  z2 = _z2; bbpsw = _bbw; psw = _w;
    }

    ProcInfo pinfo;

    size_t trials;

    std::vector<double> weights;

    double mur, muf, muq, aqed, aqcd;

    std::vector<Particle> ctparts;

    int ijt, kt, i, j, k;

    double z1, z2, bbpsw, psw;
  };

  /// @brief A streamer for Event
  std::ostream &operator<<(std::ostream& s, const Event& e) {
    s << "Event "    << e.pinfo  << " {\n"
      << "  trials=" << e.trials << ",weights=(" << e.weights[0];

    for (size_t i=1; i<e.weights.size(); ++i) { s << "," << e.weights[i]; }

    s << ")\n  mur=" << e.mur  << ", muf=" << e.muf  << ", muq=" << e.muq
      << ",aqed="    << e.aqed << ",aqcd=" << e.aqcd << "\n";

    for (const Particle& p : e) { s << "  " << p << "\n"; }

    if (!e.ctparts.empty() || e.psw) {
      s << "  (" << e.ijt << ","      << e.kt << ")->("  << e.i << "," << e.j
        << ","   << e.k   << "), z1=" << e.z1 << ", z2=" << e.z2
        << ", bbpsw=" << e.bbpsw << ", psw=" << e.psw << "\n";
      for (size_t i=0; i<e.ctparts.size(); ++i) {
        s << "  " << e.ctparts[i] << "\n";
      }
    }
    return s << "}";
  }

}// end of namespace LHEH5

#endif
