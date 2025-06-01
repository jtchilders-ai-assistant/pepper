// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_LHEH5_READER_H
#define PEPPER_LHEH5_READER_H

#include "pepper/lheh5/labels.h"
#include "pepper/lheh5/utils.h"

#include <highfive/H5File.hpp>
#include <highfive/H5FileDriver.hpp>
#include <highfive/H5DataSet.hpp>

//#include <mpi.h>
#include <unistd.h>

namespace LHEH5 {

  /// A reader for LHEH5 files
  class Reader {
  public:

    /// @brief Nullary constructor
    Reader() : m_hasRandomNums(false) {}

    /// @brief A method to construct the file header
    void readHeader(const HighFive::File& file) {
      HighFive::DataTransferProps props;
      //#if MPI_FOUND && H5_HAVE_PARALLEL
      //props.add(HighFive::UseCollectiveIO{});
      //#endif
      file.getDataSet("version").read(version_number, props);
      file.getDataSet("init").read(init_data,  props);
      file.getDataSet("procInfo").read(pinfo,  props);

      HighFive::DataSet events(file.getDataSet("events"));
      HighFive::Attribute a(events.getAttribute(events.listAttributeNames().front()));
      a.read(wnames);
      // weight names appended to LHEF event keys, delete preceding keys
      size_t nkeys = LHEH5::lhef_event_keys().size();
      while (nkeys--)  wnames.erase(wnames.begin());

      m_hasRandomNums = file.exist("randomNumbers");
      if (m_hasRandomNums) {
        file.getDataSet("randomNumbers").read(rnd_nums, props);
        file.getDataSet("randomNumbersInfo").read(rnd_nums_info, props);
      }

      m_hasSummaryStats = file.exist("runStatistics");
      if (m_hasSummaryStats) {
        file.getDataSet("generatedResult").read(xsec, props);
        file.getDataSet("runStatistics").read(runStats, props);
      }
    }

    /// @brief A method to construct the events
    void readContent(HighFive::File& file, size_t first, size_t n_events) {
      HighFive::DataTransferProps props;
      //#if MPI_FOUND && H5_HAVE_PARALLEL
      //props.add(HighFive::UseCollectiveIO{});
      //#endif
      HighFive::DataSet events(file.getDataSet("events"));
      std::vector<size_t> eoffsets{first,0};
      std::vector<size_t> ecounts{n_events,LHEH5::lhef_event_keys().size()+wnames.size()};
      events.select(eoffsets,ecounts).read(evts,props);
      HighFive::DataSet particles(file.getDataSet("particles"));
      std::vector<size_t> poffsets{(size_t)evts.front()[2],0};
      size_t nps(n_events*(evts[1][2]-evts[0][2]));
      std::vector<size_t> pcounts{nps,13};
      particles.select(poffsets,pcounts).read(parts,props);
      if (file.exist("ctevents")) {
        HighFive::DataSet ctevents(file.getDataSet("ctevents"));
        std::vector<size_t> cteoffsets{first,0};
        std::vector<size_t> ctecounts{n_events,9};
        ctevents.select(cteoffsets,ctecounts).read(ctevts,props);
        HighFive::DataSet ctparticles(file.getDataSet("ctparticles"));
        std::vector<size_t> ctpoffsets{(size_t)evts.front()[2],0};
        std::vector<size_t> ctpcounts{nps,4};
        ctparticles.select(ctpoffsets,ctpcounts).read(ctparts,props);
      }
    }

    /// @brief Returns the version array
    inline const std::array<int,3>& version() const { return version_number; }

    /// @brief Returns the list of initialisation data (beams, energies, etc.)
    inline const std::vector<double>& initData() const { return init_data; }

    /// @brief The complete process info matrix
    inline const std::vector<std::vector<double>>& processInfo() const { return pinfo; }

    /// @brief Toggle to determine whether this file includes random numbers
    inline bool hasRandomNumbers() const { return m_hasRandomNums; }

    /// @brief The total cross-section
    inline double crossSection() const {
      if (m_hasSummaryStats) {
        return xsec[0];
      }
      return 0.;
    }
    /// @brief The total cross-section error
    inline double crossSectionError() const {
      if (m_hasSummaryStats) {
        return xsec[1];
      }
      return 0.;
    }

    /// @brief The total cross-section
    inline double integrationCrossSection() const {
      double xs = 0.;
      for (const auto& item : pinfo) { xs += item[3]; }
      return xs;
    }

    /// @brief The cross-section and its error (if available)
    inline const std::array<double,2>& generatedResult() const { return xsec; }

    /// @brief Summary statistics of the run
    ///
    /// Number of trials, number of non-zero trials
    /// after cuts, and non-zero number of trials
    inline const std::array<long,3>& runStatistics() const { return runStats; }

    /// @brief Random numbers per process
    inline const std::vector<std::vector<double>>& randomNumbers() const { return rnd_nums; }

    /// @brief Random number info per process
    inline const std::vector<std::vector<int>>& randomNumbersInfo() const { return rnd_nums_info; }

    /// @brief List of weight names
    inline const std::vector<std::string>& weightNames() const { return wnames; }

    inline size_t numProcesses() const { return pinfo.size(); }

    /// @brief Returns the ProcInfo object corresponding to process @a pid
    inline ProcInfo processInfo(const size_t pid) const {
      return ProcInfo(pid,pinfo[pid][1],pinfo[pid][2], pinfo[pid][5],pinfo[pid][3],pinfo[pid][4]);
    }

    /// @brief Boolean to determine whether there are counter-events
    inline bool isNLO() const {
      bool res = false;
      for (size_t i=0; i<pinfo.size(); ++i) {
        res |= pinfo[i][2] > 0;
      }
      return res;
    }

    /// @brief The total number of events
    inline size_t numEvents() const { return evts.size(); }

    /// @brief The maximum number of particles encountered
    inline size_t maxParticles() const {
      size_t ptcl_max = 0;
      for (size_t i=0; i<evts.size(); ++i) {
        ptcl_max = std::max(ptcl_max, (size_t)evts[i][1]);
      }
      return ptcl_max;
    }

    /// @brief The LHEH5 event at position @a i
    inline Event event(size_t i) const {
      std::vector<double> wgts(evts[i].begin()+LHEH5::lhef_event_keys().size(),evts[i].end());

      Event e(processInfo(evts[i][0]? evts[i][0]-1 : 0), evts[i][3], wgts,
						  evts[i][6], evts[i][5], evts[i][4], evts[i][7], evts[i][8]);

      double wgt = 0.;
      for (const double w : wgts) { wgt += std::abs(w); }
      if (!wgt)  return e;

      for (int n=0; n<evts[i][1]; ++n) {
        e.push_back(getParticle(evts[i][2]-evts[0][2]+n));
      }
      if (!ctevts.empty()) {
        e.AddCTInfo(ctevts[i][0], ctevts[i][1], ctevts[i][2],
										ctevts[i][3], ctevts[i][4], ctevts[i][5],
										ctevts[i][6], ctevts[i][7], ctevts[i][8]);
				if (ctevts[i][0]>=0 && ctevts[i][1]>=0) {
          const int nend = evts[i][1]+(ctevts[i][0]>=0? 1 : 0);
					for (int n=0; n<nend; ++n) {
						e.ctparts.push_back(getCTParticle(evts[i][2]-evts[0][2]+n));
          }
        }
      }
      return e;
    }

  private:

    inline Particle getParticle(size_t i) const {
      return Particle(parts[i][0], parts[i][1], parts[i][2],  parts[i][3],
											parts[i][4], parts[i][5], parts[i][6],  parts[i][7],
											parts[i][8], parts[i][9], parts[i][10], parts[i][12]);
    }

    inline Particle getCTParticle(size_t i) const {
      return Particle(-1, -1, -1, -1, -1, -1,
                      ctparts[i][0], ctparts[i][1],
                      ctparts[i][2], ctparts[i][3],
                      -1, -1);
    }

    // Boolean to check whether the file has random numbers
    bool m_hasRandomNums, m_hasSummaryStats;

    // The format version
    std::array<int,3> version_number;

    // Initialisation data (beams, PDFs, etc.)
    std::vector<double> init_data;

    // Lists of event data, particles and process information
    std::vector<std::vector<double> > evts, parts, pinfo;

    // Lists of event data, particles and process information for counter events
    std::vector<std::vector<double> > ctevts, ctparts;

    // Lists of random numbers for each process
    std::vector<std::vector<double> > rnd_nums;

    // Lists of random number info for each process
    std::vector<std::vector<int> > rnd_nums_info;

    // List of weight names
    std::vector<std::string> wnames;

    // The cross-section and cross-section error
    std::array<double,2> xsec;

    // The summary statistics
    std::array<long,3> runStats;

  }; // end of struct LHEFile

}// end of namespace LHEH5

#endif
