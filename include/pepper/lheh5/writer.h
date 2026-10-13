/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LHEH5_WRITER_H
#define PEPPER_LHEH5_WRITER_H

#include "pepper/lheh5/labels.h"
#include "pepper/lheh5/utils.h"

#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <highfive/H5File.hpp>
#include <highfive/H5DataSet.hpp>
PEPPER_SUPPRESS_WARNINGS_POP

#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>

namespace LHEH5 {

  /// A writer for LHEH5 files
  class Writer {
  public:

    using MAX_COMPRESSION = std::integral_constant<size_t, 9>;

    /// @brief Constructor
    Writer(const std::string& outfile, const bool hasnlo,
           const bool hasrandoms, const bool compress)
       : m_hasnlo(hasnlo), m_hasrandoms(hasrandoms),
         m_compress(compress), m_clevel(MAX_COMPRESSION{}),
         m_pmax(0), m_elen(0), m_plen(0), m_ctplen(0),
         m_p4len(0), m_rlen(0), m_offset(0) {
      p_file = std::make_unique<HighFive::File>(outfile,
                                HighFive::File::OpenOrCreate | HighFive::File::Truncate);
    }

    /// @brief Destructor
    inline ~Writer() { m_dss.clear(); }

    /// @brief Set the compression level
    void setCompressionLevel(size_t level) {
      if (level > MAX_COMPRESSION{}) {
        throw std::invalid_argument("Max compression level is " + std::to_string(MAX_COMPRESSION{}));
      }
      m_clevel = level;
    }

    /// @brief Set the HDF5 file metadata
    void setHeader(const std::vector<double>& idata,
                   const std::vector<std::vector<double>>& pdata,
                   const std::vector<std::vector<int>>& rnd_info = {{}},
                   const std::vector<std::string>& metadata = {}) {
      // save file format version
      HighFive::DataTransferProps xfer_props;
      m_dss["version"] = p_file->createDataSet<int>("version",
                                 HighFive::DataSpace::From(LHEH5::format_version));
      m_dss["version"].write(LHEH5::format_version, xfer_props);
      // save file metadata
      const std::vector<std::string>& inames = LHEH5::hdf5_file_keys();
      HighFive::DataSetCreateProps props;
      m_dss["init"] = p_file->createDataSet<double>("init", HighFive::DataSpace::From(idata));
      m_dss["init"].write(idata, xfer_props);
      m_dss["init"].createAttribute<std::string>("properties", HighFive::DataSpace::From(inames)).write(inames);
      // Validate before writing anything, such that an ill-sized metadata
      // vector is rejected instead of being written out in part.
      if (metadata.size() != 0 && metadata.size() != 3 && metadata.size() != 4) {
        throw std::range_error {"Expected 0, 3 or 4 strings (generator name "
                                "and version, phase-space generator, and "
                                "description)!"};
      }
      // Write all four attributes unconditionally, so that readers can rely on
      // their presence for the current format version. Entries that the caller
      // did not supply are written as empty strings.
      const std::string empty_string;
      const auto entry = [&metadata, &empty_string](const std::size_t i) -> const std::string& {
        return (i < metadata.size()) ? metadata[i] : empty_string;
      };
      m_dss["init"].createAttribute<std::string>("generatorName", HighFive::DataSpace::From(entry(0))).write(entry(0));
      m_dss["init"].createAttribute<std::string>("generatorVersion", HighFive::DataSpace::From(entry(1))).write(entry(1));
      m_dss["init"].createAttribute<std::string>("phasespaceGenerator", HighFive::DataSpace::From(entry(2))).write(entry(2));
      m_dss["init"].createAttribute<std::string>("description", HighFive::DataSpace::From(entry(3))).write(entry(3));
      // save process metadata
      const bool hasNrandomNums = !pdata.empty() && pdata.front().size() > 6; //< optional numRandomNumbers column
      const std::vector<std::string>& pnames = LHEH5::hdf5_process_keys(hasNrandomNums);
      m_dss["procInfo"] = p_file->createDataSet<double>("procInfo", HighFive::DataSpace::From(pdata));
      m_dss["procInfo"].write(pdata, xfer_props);
      m_dss["procInfo"].createAttribute<std::string>("properties", HighFive::DataSpace::From(pnames)).write(pnames);
      if (m_hasrandoms) {
        if (rnd_info.empty()) {
          throw std::range_error("Expected non-zero length for random number metadata!");
        }
        m_rlen = std::round(pdata.front()[6]);
        m_dss["randomNumbersInfo"] = p_file->createDataSet<int>("randomNumbersInfo",
                                             HighFive::DataSpace::From(rnd_info));
        m_dss["randomNumbersInfo"].write(rnd_info, xfer_props);
        m_dss["randomNumbersInfo"].createAttribute("properties", LHEH5::random_number_keys());
      }
    }

    /// @brief Initialize file
    ///
    /// The weight names follow the LHEF event keys in the events data set.
    /// They start with NOMINAL, and must be given in the order in which the
    /// weights are stored in the events that are loaded. They default to
    /// Pepper's weight columns; other generators should pass their own.
    void initialize(const size_t max_particles, const size_t nevts,
                    const std::vector<std::string>& wnames = LHEH5::pepper_weight_keys()) {
      size_t cachelen = std::min(1000000ul,nevts);
      m_pmax = max_particles;
      // the event metadata keys, followed by the weight stream names
      std::vector<std::string> enames = LHEH5::lhef_event_keys();
      enames.insert(enames.end(), wnames.cbegin(), wnames.cend());
      size_t ewlen = enames.size();
      m_elen = ewlen;
      // Set up properties
      size_t chunksize = std::min(cachelen,100ul);
      HighFive::DataSetCreateProps props;
      if (m_compress) {
        props.add(HighFive::Chunking({chunksize, ewlen}));
        props.add(HighFive::Deflate(m_clevel));
      }
      HighFive::DataSetCreateProps p_props;
      if (m_compress) {
        p_props.add(HighFive::Chunking({chunksize*m_pmax, ewlen}));
        p_props.add(HighFive::Deflate(m_clevel));
      }
      // Set up Datasets
      m_dss["events"] = p_file->createDataSet<double>("events",
                                HighFive::DataSpace({nevts,ewlen}), props);
      m_ecache.reserve(cachelen);
      for (size_t i=0; i<m_ecache.size(); ++i) { m_ecache[i].reserve(ewlen); }
      int fmt = 100*LHEH5::format_version[0] +
                 10*LHEH5::format_version[1] +
                    LHEH5::format_version[2];
      m_dss["events"].createAttribute<std::string>(fmt < 210? "events" : "properties",
                      HighFive::DataSpace::From(enames)).write(enames);
      const std::vector<std::string>& pnames = LHEH5::lhef_particle_keys();
      m_plen = pnames.size();
      m_dss["particles"] = p_file->createDataSet<double>("particles",
                                   HighFive::DataSpace({nevts*m_pmax,m_plen}), p_props);
      m_pcache.reserve(cachelen*m_pmax);
      for (size_t i=0; i<m_pcache.size(); ++i) { m_pcache[i].reserve(m_plen); }
      m_dss["particles"].createAttribute<std::string>("properties",
                         HighFive::DataSpace::From(pnames)).write(pnames);
      if (m_hasnlo) {
        const std::vector<std::string>& ctpnames = LHEH5::lhef_ctparticle_keys();
        m_ctplen = ctpnames.size();
        m_dss["ctevents"] = p_file->createDataSet<double>("ctevents",
                                    HighFive::DataSpace({nevts,m_ctplen}), props);
        m_ctecache.reserve(cachelen);
        for (size_t i=0; i<m_ctecache.size(); ++i) { m_ctecache[i].reserve(m_ctplen); }
        m_dss["ctevents"].createAttribute<std::string>(fmt < 210? "ctevents" : "properties",
                          HighFive::DataSpace::From(ctpnames)).write(ctpnames);
        const std::vector<std::string> p4names = { "px", "py", "pz", "e" };
        m_p4len = p4names.size();
        m_dss["ctparticles"]=p_file->createDataSet<double>("ctparticles",
                                     HighFive::DataSpace({nevts*m_pmax,m_p4len}), p_props);
        m_ctpcache.reserve(cachelen*m_pmax);
        for (size_t i=0; i<m_ctpcache.size(); ++i) { m_ctpcache[i].reserve(m_p4len); }
        m_dss["ctparticles"].createAttribute<std::string>("properties",
                             HighFive::DataSpace::From(p4names)).write(p4names);
      }
      if (m_hasrandoms) {
        HighFive::DataSetCreateProps r_props;
        if (m_compress) {
          r_props.add(HighFive::Chunking({chunksize, m_rlen}));
          r_props.add(HighFive::Deflate(m_clevel));
        }
        m_dss["randomNumbers"] = p_file->createDataSet<double>("randomNumbers",
                                         HighFive::DataSpace({nevts,m_rlen}), r_props);
      }
    }

    /// @brief Load @a evt data into cache
    void load(Event&& evt) {
      double nup = evt.size()? (double)evt.size() : std::move(evt.pmax);
      std::vector<double> evtdata{ evt.pid+1., nup, double(m_offset+m_ecache.size())*m_pmax };
      evtdata.reserve(evt.data.size()+3);
      evtdata.insert(std::end(evtdata),
                     std::make_move_iterator(std::begin(evt.data)),
                     std::make_move_iterator(std::end(evt.data)));
      // events with a different number of weights would otherwise be
      // silently truncated or padded with zeros when written
      if (evtdata.size() != m_elen) {
        throw std::length_error("Event has " + std::to_string(evtdata.size()) +
                                " columns, but the events data set has " +
                                std::to_string(m_elen) + "!");
      }
      m_ecache.push_back(std::move(evtdata));
      for (Particle& p : evt) {
        m_pcache.push_back(std::move(p.data));
      }
      // pad with empty vector if need be
      for (size_t i=evt.size(); i<m_pmax; ++i) {
        m_pcache.emplace_back(m_plen,0.);
      }
      if (m_hasnlo) {
        m_ctecache.push_back(std::move(evt.ctdata));
        for (Particle& p : evt.ctparticles) {
          m_ctpcache.emplace_back(std::make_move_iterator(p.data.begin()+6),
                                  std::make_move_iterator(p.data.begin()+10));
        }
        // pad with empty vector if need be
        for (size_t i=evt.ctparticles.size(); i<m_pmax; ++i) {
          m_ctpcache.emplace_back(m_p4len,0.);
        }
      }
      if (m_hasrandoms)  m_rancache.push_back(std::move(evt.rnds));
    }

    /// @brief Write data to file
    void write() {
      if (m_ecache.empty()) return;
      size_t cachelen = m_ecache.size();
      HighFive::DataTransferProps xfer_props;
      m_dss["events"].select({m_offset,0},
                             {cachelen,m_ecache.front().size()}).write(m_ecache,xfer_props);
      m_ecache.clear();
      m_dss["particles"].select({m_offset*m_pmax,0},
                                {cachelen*m_pmax,m_pcache.front().size()}).write(m_pcache,xfer_props);
      m_pcache.clear();
      if (m_hasnlo) {
        m_dss["ctevents"].select({m_offset,0},
                                 {cachelen,m_ctecache.front().size()}).write(m_ctecache,xfer_props);
        m_ctecache.clear();
        m_dss["ctparticles"].select({m_offset*m_pmax,0},
                                    {cachelen*m_pmax,m_ctpcache.front().size()}).write(m_ctpcache,xfer_props);
        m_ctpcache.clear();
      }
      if (m_hasrandoms) {
        m_dss["randomNumbers"].select({m_offset,0},{cachelen,m_rlen}).write(m_rancache, xfer_props);
        m_rancache.clear();
      }
      m_offset += cachelen;
    }

    /// @brief Set summary statistics
    void setSummaryStatistics(const std::array<double,2>& xs, const std::array<long,3>& stats) {
      // Set cross-section result
      HighFive::DataTransferProps props;
      m_dss["generatedResult"] = p_file->createDataSet<double>("generatedResult",
                                         HighFive::DataSpace::From(xs));
      m_dss["generatedResult"].write(xs, props);
      m_dss["generatedResult"].createAttribute("properties", LHEH5::cross_section_keys());

      // Set run statistics
      m_dss["runStatistics"] = p_file->createDataSet<long>("runStatistics",
                                HighFive::DataSpace::From(stats));
      m_dss["runStatistics"].write(stats, props);
      m_dss["runStatistics"].createAttribute("properties", LHEH5::stats_keys());
    }

  private:

    std::unique_ptr<HighFive::File> p_file;

    std::map<std::string,HighFive::DataSet> m_dss;

    std::vector<std::vector<double> > m_ecache, m_pcache;

    std::vector<std::vector<double> > m_ctecache, m_ctpcache, m_rancache;

    const bool m_hasnlo;

    const bool m_hasrandoms;

    const bool m_compress;

    size_t m_clevel, m_pmax, m_elen, m_plen, m_ctplen, m_p4len, m_rlen, m_offset;
  };

}// end of namespace LHEH5

#endif
