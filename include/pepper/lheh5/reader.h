/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LHEH5_READER_H
#define PEPPER_LHEH5_READER_H

#include "pepper/lheh5/labels.h"
#include "pepper/lheh5/utils.h"

#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <highfive/H5File.hpp>
#include <highfive/H5DataSet.hpp>
PEPPER_SUPPRESS_WARNINGS_POP

namespace LHEH5 {

  /// @brief A reader for LHEH5 files
  class Reader {
  public:

    /// @brief Nullary constructor
    Reader() : m_hasRandomNums(false) {}

    /// @brief A method to construct the file header
    void readHeader(const HighFive::File& file) {
      HighFive::DataTransferProps props;
      file.getDataSet("version").read(version_number, props);

      HighFive::DataSet filedata(file.getDataSet("init"));
      filedata.read(init_data,  props);
      m_metadata.clear();
      if (filedata.hasAttribute("generatorName")) {
        std::string attr{""};
        filedata.getAttribute("generatorName").read(attr);
        m_metadata.push_back(attr);
        filedata.getAttribute("generatorVersion").read(attr);
        m_metadata.push_back(attr);
        filedata.getAttribute("phasespaceGenerator").read(attr);
        m_metadata.push_back(attr);
        attr = "";
        if (filedata.hasAttribute("description")) {
          filedata.getAttribute("description").read(attr);
        }
        m_metadata.push_back(attr);
      }

      file.getDataSet("procInfo").read(pinfo,  props);

      HighFive::DataSet events(file.getDataSet("events"));
      HighFive::Attribute a(events.getAttribute(events.listAttributeNames().front()));
      a.read(wnames);
      // weight names appended to LHEF event keys, delete preceding keys
      size_t nkeys = LHEH5::lhef_event_keys().size();
      while (nkeys--)  wnames.erase(wnames.begin());

      m_hasRandomNums = file.exist("randomNumbers");
      if (m_hasRandomNums) {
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
      HighFive::DataSet events(file.getDataSet("events"));
      std::vector<size_t> eoffsets{first,0};
      std::vector<size_t> ecounts{n_events,LHEH5::lhef_event_keys().size()+wnames.size()};
      events.select(eoffsets,ecounts).read(evts,props);
      HighFive::DataSet particles(file.getDataSet("particles"));
      std::vector<size_t> poffsets{(size_t)evts.front()[2],0};
      size_t nps(n_events*(evts[1][2]-evts[0][2]));
      std::vector<size_t> pcounts{nps,LHEH5::lhef_particle_keys().size()};
      particles.select(poffsets,pcounts).read(parts,props);
      if (file.exist("ctevents")) {
        HighFive::DataSet ctevents(file.getDataSet("ctevents"));
        std::vector<size_t> cteoffsets{first,0};
        std::vector<size_t> ctecounts{n_events,LHEH5::lhef_ctparticle_keys().size()};
        ctevents.select(cteoffsets,ctecounts).read(ctevts,props);
        HighFive::DataSet ctparticles(file.getDataSet("ctparticles"));
        std::vector<size_t> ctpoffsets{(size_t)evts.front()[2],0};
        std::vector<size_t> ctpcounts{nps,4};
        ctparticles.select(ctpoffsets,ctpcounts).read(ctparts,props);
      }
      if (m_hasRandomNums) {
        HighFive::DataSet randoms(file.getDataSet("randomNumbers"));
        size_t rlen = std::round(pinfo.front()[6]);
        std::vector<size_t> rcounts{n_events, rlen};
        randoms.select(eoffsets,rcounts).read(rnd_nums,props);
      }
    }

    /// @brief Returns the version array
    inline const std::array<int,3>& version() const { return version_number; }

    /// @brief Returns the list of initialization data (beams, energies, etc.)
    inline const std::vector<double>& initData() const { return init_data; }

    /// @brief The complete process info matrix
    inline const std::vector<std::vector<double>>& processInfo() const { return pinfo; }

    /// @brief Toggle to determine whether this file includes random numbers
    inline bool hasRandomNumbers() const { return m_hasRandomNums; }

    /// @brief The file metadata
    inline const std::vector<std::string>& metadata() const { return m_metadata; }

    /// @brief The total cross-section
    inline double crossSection() const {
      if (m_hasSummaryStats) { return xsec[0]; }
      return 0.;
    }
    /// @brief The total cross-section error
    inline double crossSectionError() const {
      if (m_hasSummaryStats) { return xsec[1]; }
      return 0.;
    }

    /// @brief The cross-section for queried events
    inline double queriedCrossSection() const { return sumw/(double)ntrials; }

    inline double queriedCrossSectionError() const {
      if (ntrials == 0)  return std::numeric_limits<double>::infinity();
      double xs = queriedCrossSection();
      if (ntrials < 2)  return std::abs(xs);
      return std::sqrt((sumw2 / (double)ntrials - xs*xs) / ((double)ntrials - 1.0));
    }
    /// @brief The sum of weights for queried events
    inline double queriedSumw() const { return sumw; }

    /// @brief The sum of squared weights for queried events
    inline double queriedSumw2() const { return sumw2; }

    /// @brief The number of trials for queried events
    inline long queriedNumTrials() const { return ntrials; }

    /// @brief The number of raw queried events
    inline long queriedNumEvents() const { return nevts; }

    /// @brief The total cross-section
    inline double integrationCrossSection() const {
      double xs = 0.;
      for (const std::vector<double>& item : pinfo) { xs += item[3]; }
      return xs;
    }

    /// @brief The cross-section and its error (if available)
    inline const std::array<double,2>& generatedResult() const { return xsec; }

    /// @brief Summary statistics of the run
    ///
    /// Number of trials, number of non-zero trials
    /// after cuts, and non-zero number of trials
    inline const std::array<long,3>& runStatistics() const { return runStats; }

    /// @brief Random number info per process
    inline const std::vector<std::vector<int>>& randomNumbersInfo() const { return rnd_nums_info; }

    /// @brief List of weight names
    inline const std::vector<std::string>& weightNames() const { return wnames; }

    inline size_t numProcesses() const { return pinfo.size(); }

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
      double ptcl_max = 0.;
      for (size_t i=0; i<evts.size(); ++i) {
        ptcl_max = std::max(ptcl_max, evts[i][1]);
      }
      return ptcl_max;
    }

    /// @brief The LHEH5 event at position @a i
    inline Event event(size_t i) {
      // calculate the event weight
      double wgt = evts[i][LHEH5::lhef_event_keys().size()];
      ++nevts;
      sumw += wgt;
      sumw2 += wgt*wgt;
      ntrials += std::round(evts[i][3]);
      // construct the base event
      size_t pid = evts[i][0]? evts[i][0]-1 : 0;
      Event e{ (double)pid, std::max(pinfo[pid][1], pinfo[pid][2]+1),
               std::vector<double>( std::make_move_iterator(evts[i].begin()+3),
                                     std::make_move_iterator(evts[i].end()) ) };
      // if the weight is 0, don't bother construcing the particles
      if (!wgt)  return e;
      // weight non-zero, add the particles
      size_t offset = evts[i][2]-evts[0][2];
      for (size_t n=0; n<evts[i][1]; ++n) {
        e.emplace_back(std::move(parts[offset+n]));
      }
      // in case of NLO, add the counter events
      if (ctevts.size()) {
				if (ctevts[i][0]>=0 && ctevts[i][1]>=0) {
          const size_t nend = evts[i][1]+(ctevts[i][0]>=0? 1 : 0);
					for (size_t n=0; n<nend; ++n) {
						e.ctparticles.emplace_back(-1, -1, -1, -1, -1, -1,   std::move(ctparts[i][0]),
                                       std::move(ctparts[i][1]), std::move(ctparts[i][2]),
                                       std::move(ctparts[i][3]), -1, -1);
          }
        }
        e.AddCTInfo(std::move(ctevts[i]));
      }
      if (m_hasRandomNums)  e.AddRandomNumbers(std::move(rnd_nums[i]));
      return e;
    }

  private:

    // Boolean to check whether the file has random numbers
    bool m_hasRandomNums, m_hasSummaryStats;

    // The format version
    std::array<int,3> version_number;

    // Initialisation data (beams, PDFs, etc.)
    std::vector<double> init_data;

    // Lists of event data, particles and process information
    std::vector<std::vector<double>> evts, parts, pinfo;

    // Lists of event data, particles and process information for counter events
    std::vector<std::vector<double>> ctevts, ctparts;

    // Lists of random numbers for each process
    std::vector<std::vector<double>> rnd_nums;

    // Lists of random number info for each process
    std::vector<std::vector<int>> rnd_nums_info;

    // File metadata
    std::vector<std::string> m_metadata;

    // List of weight names
    std::vector<std::string> wnames;

    // The cross-section and cross-section error
    std::array<double,2> xsec;

    // The summary statistics
    std::array<long,3> runStats;

    // Running sumw counters for selected events
    double sumw = 0., sumw2 = 0.;

    // Running event counters for selected events
    long ntrials = 0, nevts = 0;

  }; // end of struct LHEFile

}// end of namespace LHEH5

#endif
