/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LHEH5_UTILS_H
#define PEPPER_LHEH5_UTILS_H

#include <iostream>
#include <string>
#include <vector>

namespace LHEH5 {

  /// @brief A helper struct representing a process
  struct ProcInfo {

    /// @name Constructors
    /// @{

    inline ProcInfo(int pid, int nplo, int npnlo, double unitwgt, double xsec, double err) : _pid(pid) {
      data = { (double)nplo, (double)npnlo, unitwgt, xsec, err };
    }

    inline ProcInfo(int pid, const std::vector<double>& pinfo)
               : _pid(pid), data(pinfo) { }

    inline ProcInfo(int pid, std::vector<double>&& pinfo)
               : _pid(pid), data(std::move(pinfo)) { }

    /// @}

    /// @name Access methods
    /// @{

    int pid() const { return _pid; }

    /// LO particle multiplicity, counting all particles, incoming and
    /// outgoing; -1 for NLO processes. Together with @ref npnlo this gives
    /// the per-event stride of the "particles" data set as
    /// max(nplo, npnlo + 1).
    int nplo() const { return static_cast<int>(data[0]); }

    /// NLO particle multiplicity of the underlying Born configuration,
    /// counting all particles, incoming and outgoing, i.e. one less than
    /// that of the real-emission configuration; -1 for LO processes.
    int npnlo() const { return static_cast<int>(data[1]); }

    double unitwgt() const { return data[2]; }

    double xsec() const { return data[3]; }

    double err() const { return data[4]; }

    /// @}

    int _pid;

    std::vector<double> data;
  };

  /// @brief A streamer for ProcInfo
  std::ostream &operator<<(std::ostream& s, const ProcInfo& p) {
    return s << "[pid="    << p.pid()   << ", nplo="    << p.nplo()
             << ", npnlo=" << p.npnlo() << ", unitwgt=" << p.unitwgt()
             << ", xsec="  << p.xsec()  << "]";
  }

  /// @brief A helper struct representing a particle
  struct Particle {

    /// @name Constructors
    /// @{

    inline Particle(int id, int st, int mo1, int mo2, int cl1, int cl2,
                    double px, double py, double pz, double e, double m, int sp) {
      data = { (double)id, (double)st, (double)mo1,
               (double)mo2, (double)cl1, (double)cl2,
               px, py, pz, e, m, (double)sp };
    }

    inline Particle(const std::vector<double>& ptcl) : data(ptcl) { }

    inline Particle(std::vector<double>&& ptcl) : data(std::move(ptcl)) { }

    /// @}

    /// @name Access methods
    /// @{

    int id() const { return static_cast<int>(data[0]); }

    int st() const { return static_cast<int>(data[1]); }

    int mo1() const { return static_cast<int>(data[2]); }

    int mo2() const { return static_cast<int>(data[3]); }

    int cl1() const { return static_cast<int>(data[4]); }

    int cl2() const { return static_cast<int>(data[5]); }

    double px() const { return data[6]; }

    double py() const { return data[7]; }

    double pz() const { return data[8]; }

    double e() const { return data[9]; }

    double m() const { return data[10]; }

    int sp() const { return static_cast<int>(data[11]); }

    /// @}

    std::vector<double> data;
  };

  /// @brief A streamer for Particle
  std::ostream &operator<<(std::ostream& s, const Particle& p) {
    return s << "{id="  << p.id() << ", st="  << p.st()  << ", mo=[" << p.mo1() << ","
             << p.mo2() << "]"    << ", cl=[" << p.cl1() << ","      << p.cl2() << "]"
						 << ", p=(" << p.e()  << ","      << p.px()  << ","      << p.py()  << ","
             << p.pz()  << ")}";
  }

  /// @brief A helper struct representing an Event (i.e. a list of Particles)
  struct Event : public std::vector<Particle> {

    /// @name Constructors
    /// @{

    inline Event(double id, double np, size_t trials, std::vector<double> wgts,
                 double mur, double muf, double muq, double aqed, double aqcd)
               : pid(id), pmax(np) {
      data = { (double)trials, mur, muf, muq, aqed, aqcd };
      data.insert(std::end(data),
                  std::make_move_iterator(std::begin(wgts)),
                  std::make_move_iterator(std::end(wgts)));
      ctdata = { -1., -1., -1., -1., -1., 0., 0., 0., 0. };
    }

    inline Event(double id, double np, const std::vector<double>& evt)
              : pid(id), pmax(np), data(evt) {
      ctdata = { -1., -1., -1., -1., -1., 0., 0., 0., 0. };
    }

    inline Event(double id, double np, std::vector<double>&& evt)
               : pid(id), pmax(std::move(np)), data(std::move(evt)) {
      ctdata = { -1., -1., -1., -1., -1., 0., 0., 0., 0. };
    }

    /// @}

    /// @name Setter methods
    /// @{

    inline void AddCTInfo(int ijt, int kt, int i, int j, int k,
                          double z1, double z2, double bbpsw, double psw) {
      ctdata = { (double)ijt, (double)kt, (double)i, (double)j,
                 (double)k, z1, z2, bbpsw, psw };
    }

    inline void AddCTInfo(const std::vector<double>& ctevt) { ctdata = ctevt; }

    inline void AddCTInfo(std::vector<double>&& ctevt) {  ctdata = std::move(ctevt); }

    inline void AddRandomNumbers(std::vector<double>&& randat) { rnds = std::move(randat); }

    /// @}

    /// @name Access methods
    /// @{

    size_t trials() const { return static_cast<size_t>(data[0]); }

    double mur() const { return data[1]; }

    double muf() const { return data[2]; }

    double muq() const { return data[3]; }

    double aqed() const { return data[4]; }

    double aqcd() const { return data[5]; }

    vector<double> weights() const {
      return std::vector<double>(data.begin()+6,data.end());
    }

    int ijt() const { return static_cast<int>(ctdata[0]); }

    int kt() const { return static_cast<int>(ctdata[1]); }

    int i() const { return static_cast<int>(ctdata[2]); }

    int j() const { return static_cast<int>(ctdata[3]); }

    int k() const { return static_cast<int>(ctdata[4]); }

    double z1() const { return ctdata[5]; }

    double z2() const { return ctdata[6]; }

    double bbpsw() const { return ctdata[7]; }

    double psw() const { return ctdata[8]; }

    /// @}

    double pid, pmax;

    std::vector<double> data;

    std::vector<double> ctdata;

    std::vector<double> rnds;

    std::vector<Particle> ctparticles;

  };

  /// @brief A streamer for Event
  std::ostream &operator<<(std::ostream& s, const Event& e) {
    s << "Event "    << e.pid    << " {\n"
      << "  trials=" << e.trials() << ", weights=(";

    for (double w : e.weights()) { s << "," << w; }

    s << ")\n  mur=" << e.mur()   << ", muf=" << e.muf()   << ", muq="
      << e.muq()     << ", aqed=" << e.aqed() << ", aqcd=" << e.aqcd() << "\n";

    for (const Particle& p : e) { s << "  " << p << "\n"; }

    if (e.ctparticles.size() || e.psw()) {
      s << "  ("   << e.ijt() << ","        << e.kt()    << ")->("   << e.i()
        << ","     << e.j()   << ","        << e.k()     << "), z1=" << e.z1()
        << ", z2=" << e.z2()  << ", bbpsw=" << e.bbpsw() << ", psw=" << e.psw()  << "\n";
      for (const Particle& p : e.ctparticles) { s << "  " << p << "\n"; }
    }
    return s << "}";
  }

}// end of namespace LHEH5

#endif
