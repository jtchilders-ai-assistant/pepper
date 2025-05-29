// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_LHEH5_WRITER_H
#define PEPPER_LHEH5_WRITER_H

#include "pepper/lheh5/labels.h"
#include "pepper/lheh5/utils.h"

#include <highfive/H5File.hpp>
#include <highfive/H5FileDriver.hpp>
#include <highfive/H5DataSet.hpp>

#include <map>
#include <memory>
#include <vector>
#include <string>

namespace LHEH5 {

  /// A writer for LHEH5 files
  class Writer {
  public:

    using COMPRESSION_LEVEL = std::integral_constant<size_t, 9>;

    /// @brief Constructor
    Writer(const std::string& outfile, const bool hasnlo,
           const bool hasrandoms, const bool compress)
       : m_hasnlo(hasnlo), m_hasrandoms(hasrandoms),
         m_compress(compress),
         m_ncache(0), m_events(0), m_offset(0), m_nmax(0) {
      //HighFive::FileAccessProps fprops;
      //fprops.add(HighFive::MPIOFileAccess(MPI_COMM_WORLD,MPI_INFO_NULL));
      //fprops.add(HighFive::MPIOCollectiveMetadata());
      p_file = std::make_unique<HighFive::File>(outfile,
                                HighFive::File::OpenOrCreate | HighFive::File::Truncate);
                                //fprops);
    }

    /// @brief Destructor
    inline ~Writer() { m_dss.clear(); }

    /// @brief Set the HDF5 file metadata
    void setHeader(const std::vector<double>& idata,
                   const std::vector<std::vector<double>>& pdata) {
      // save file format version
      HighFive::DataTransferProps xfer_props;
      //xfer_props.add(UseCollectiveIO{});
      m_dss["version"] = p_file->createDataSet<int>("version",
                                 HighFive::DataSpace::From(LHEH5::format_version));
      m_dss["version"].write(LHEH5::format_version, xfer_props);
      // save file metadata
      const std::vector<std::string>& inames = LHEH5::hdf5_file_keys();
      HighFive::DataSetCreateProps props;
      m_dss["init"] = p_file->createDataSet<double>("init", HighFive::DataSpace::From(idata));
      m_dss["init"].write(idata, xfer_props);
      m_dss["init"].createAttribute<std::string>("properties", HighFive::DataSpace::From(inames)).write(inames);
      // save process metadata
      const std::vector<std::string>& pnames = LHEH5::hdf5_process_keys(m_hasrandoms);
      m_dss["procInfo"] = p_file->createDataSet<double>("procInfo", HighFive::DataSpace::From(pdata));
      m_dss["procInfo"].write(pdata, xfer_props);
      m_dss["procInfo"].createAttribute<std::string>("properties", HighFive::DataSpace::From(pnames)).write(pnames);
    }

    /// @brief Initialise file
    void initialize(const size_t max_particles, const size_t nevts) {
      //size_t size(MPI::COMM_WORLD.Get_size());
      std::vector<size_t> min{1};
      min.front() *= m_ncache = nevts;
      std::vector<size_t> max(min);

      HighFive::DataSetCreateProps props;
      std::vector<std::string> enames = LHEH5::lhef_event_keys();
      m_neprops = enames.size();
      for (const std::string& w : LHEH5::lhef_weight_keys()) {
        enames.push_back(w);
      }
      min.push_back(enames.size());
      max.push_back(enames.size());
      HighFive::DataSetCreateProps evt_props;
      if (m_compress) {
        evt_props.add(HighFive::Chunking({std::min(nevts,100ul), enames.size()}));
        evt_props.add(HighFive::Deflate(COMPRESSION_LEVEL{}));
      }
      m_dss["events"] = p_file->createDataSet<double>("events",
                                HighFive::DataSpace(min,max), evt_props);
      m_ecache.reserve(m_ncache);
      for (size_t i=0; i<m_ecache.size(); ++i) {
        m_ecache[i].reserve(enames.size());
      }
      int fmt = 100*LHEH5::format_version[0] +
                 10*LHEH5::format_version[1] +
                    LHEH5::format_version[2];
      m_dss["events"].createAttribute<std::string>(fmt < 210? "events" : "properties",
                      HighFive::DataSpace::From(enames)).write(enames);
      if (m_hasnlo) {
        const std::vector<std::string>& nenames = LHEH5::lhef_ctparticle_keys();
        m_nneprops = nenames.size();
        min.back() = nenames.size();
        max.back() = nenames.size();
        m_dss["ctevents"] = p_file->createDataSet<double>("ctevents",
                                    HighFive::DataSpace(min,max), props);
        m_necache.reserve(m_ncache);
        for (size_t i=0; i<m_necache.size(); ++i) {
          m_necache[i].reserve(m_nneprops);
        }
        m_dss["ctevents"].createAttribute<std::string>("ctevents",
                          HighFive::DataSpace::From(nenames)).write(nenames);
      }
      min.front() *= max_particles;
      max.front() *= max_particles;
      const std::vector<std::string>& pnames = LHEH5::lhef_particle_keys();
      m_npprops = pnames.size();
      min.back() = pnames.size();
      max.back() = pnames.size();
      HighFive::DataSetCreateProps ptcl_props;
      if (m_compress) {
        ptcl_props.add(HighFive::Chunking({max_particles, enames.size()}));
        ptcl_props.add(HighFive::Deflate(COMPRESSION_LEVEL{}));
      }
      m_dss["particles"] = p_file->createDataSet<double>("particles",
                                   HighFive::DataSpace(min,max), ptcl_props);
      m_pcache.reserve(m_ncache*max_particles);
      for (size_t i=0; i<m_pcache.size(); ++i) { m_pcache[i].reserve(m_npprops); }
      m_dss["particles"].createAttribute<std::string>("properties",
                         HighFive::DataSpace::From(pnames)).write(pnames);
      if (m_hasnlo) {
        const std::vector<std::string> npnames = { "px", "py", "pz", "e" };
        m_nnpprops = npnames.size();
        min.back() = npnames.size();
        max.back() = npnames.size();
        m_dss["ctparticles"]=p_file->createDataSet<double>("ctparticles", HighFive::DataSpace(min,max), props);
        m_npcache.reserve(m_ncache*max_particles);
        for (size_t i=0; i<m_npcache.size(); ++i) { m_npcache[i].reserve(npnames.size()); }
        m_dss["ctparticles"].createAttribute<std::string>("properties", HighFive::DataSpace::From(npnames)).write(npnames);
      }
      m_nmax = max_particles;


    }

    /// @brief Load @a evt data into cache
    void load(const Event& evt) {
      ++m_events;
      double wratio(1.0);
      const auto weight(evt.weights[0]);
      const auto trials(evt.trials);
      size_t nup(evt.size());
      if (nup==0) nup = std::max(evt.pinfo.nplo,evt.pinfo.npnlo+1);
      m_ecache.push_back(std::vector<double>(m_neprops,-1));
      m_ecache.back().push_back(weight*wratio);
      m_ecache.back()[0]=evt.pinfo.pid+1;
      m_ecache.back()[1]=nup;
      m_ecache.back()[3]=trials;
      m_ecache.back()[4]=evt.muq;
      m_ecache.back()[5]=evt.muf;
      m_ecache.back()[6]=evt.mur;
      m_ecache.back()[8]=evt.aqcd;
      for (size_t i=0; i<evt.size(); ++i) {
        Particle p(evt[i]);
        m_pcache.push_back(std::vector<double>(m_npprops,0));
        m_pcache.back()[9]=p.e;
        m_pcache.back()[6]=p.px;
        m_pcache.back()[7]=p.py;
        m_pcache.back()[8]=p.pz;
        m_pcache.back()[10]=p.m;
        m_pcache.back()[0]=p.id;
        m_pcache.back()[12]=p.sp;
        m_pcache.back()[4]=p.cl1;
        m_pcache.back()[5]=p.cl2;
        m_pcache.back()[1]=p.st;
        m_pcache.back()[2]=p.mo1;
        m_pcache.back()[3]=p.mo2;
        m_pcache.back()[11]=0.;
      }
      for (int i=evt.size(); i<m_nmax; ++i) {
        m_pcache.push_back(std::vector<double>(m_npprops,0));
      }
      size_t rank(m_ecache.size()-1);
      m_ecache.back()[2] = (m_offset+rank)*m_nmax;
      if (m_hasnlo) {
        m_necache.push_back(std::vector<double>(m_nneprops,-1));
        if (evt.psw) {
          m_necache.back()[8]=evt.psw;
          m_necache.back()[5]=evt.z1;
          m_necache.back()[6]=evt.z2;
          m_necache.back()[0]=evt.ijt;
          m_necache.back()[1]=evt.kt;
          m_necache.back()[2]=evt.i;
          m_necache.back()[3]=evt.j;
          m_necache.back()[4]=evt.k;
          m_necache.back()[7]=evt.bbpsw;
        }
        for (size_t i=0; i<evt.ctparts.size(); ++i) {
          Particle p(evt.ctparts[i]);
          m_npcache.push_back(std::vector<double>(m_nnpprops,0));
          m_npcache.back()[0]=p.px;
          m_npcache.back()[1]=p.py;
          m_npcache.back()[2]=p.pz;
          m_npcache.back()[3]=p.e;
        }
        for (int i=evt.ctparts.size(); i<m_nmax; ++i) {
          m_npcache.push_back(std::vector<double>(m_nnpprops,0));
        }
      }
    }

    /// @brief Write data to file
    void write(const bool check_cache = false) {
      if (check_cache && m_events<m_ncache) return;
      m_events=0;
      HighFive::DataTransferProps xfer_props;
      //xfer_props.add(UseCollectiveIO{});
      size_t ncache(m_ecache.size());
      //size_t size(MPI::COMM_WORLD.Get_size());
      //size_t crank(MPI::COMM_WORLD.Get_rank());
      std::vector<int> ncaches(1,ncache);
      //MPI_Allgather(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,&ncaches[0],1,MPI::INT,MPI_COMM_WORLD);
      size_t sumcache = 0, rank = 0;
      for (size_t i=0; i<1; ++i)  { sumcache += ncaches[i]; }
      //for (size_t i=0; i<crank; ++i) { rank += ncaches[i]; }
      if (sumcache==0) return;
      for (size_t i=0; i<m_ecache.size(); ++i) { m_ecache[i][2] += rank*m_nmax; }
      rank += m_offset;
      m_offset += sumcache;
      m_dss["events"].select({rank,0},{ncache,m_ecache.front().size()}).write(m_ecache,xfer_props);
      m_ecache.clear();
      m_dss["particles"].select({rank*m_nmax,0},{ncache*m_nmax,m_pcache.front().size()}).write(m_pcache,xfer_props);
      m_pcache.clear();
      if (m_hasnlo) {
        m_dss["ctevents"].select({rank,0},{ncache,m_necache.front().size()}).write(m_necache,xfer_props);
        m_necache.clear();
        m_dss["ctparticles"].select({rank*m_nmax,0},{ncache*m_nmax,m_npcache.front().size()}).write(m_npcache,xfer_props);
        m_npcache.clear();
      }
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

    /// @brief Set random numbers
    void setRandomNumbers(const std::vector<std::vector<double>>& rnd_nums,
                          const std::vector<std::vector<int>>& rnd_nums_info) {
      // randomNumbers dataset: actual random numbers data
      HighFive::DataTransferProps xfer_props;
      HighFive::DataSetCreateProps props;
      if (m_compress) {
        props.add(HighFive::Chunking({rnd_nums.size(), m_neprops}));
        props.add(HighFive::Deflate(COMPRESSION_LEVEL{}));
      }
      m_dss["randomNumbers"] = p_file->createDataSet<double>("randomNumbers",
                                       HighFive::DataSpace::From(rnd_nums), props);
      m_dss["randomNumbers"].write(rnd_nums, xfer_props);

      // randomNumbersInfo dataset: metadata for interpretation, one row per flavour process
      m_dss["randomNumbersInfo"] = p_file->createDataSet<int>("randomNumbersInfo",
                                           HighFive::DataSpace::From(rnd_nums_info));
      m_dss["randomNumbersInfo"].write(rnd_nums_info, xfer_props);
      m_dss["randomNumbersInfo"].createAttribute("properties", LHEH5::random_number_keys());
    }

  private:

    std::unique_ptr<HighFive::File> p_file;

    std::map<std::string,HighFive::DataSet> m_dss;

    std::vector<std::vector<double> > m_ecache, m_pcache;

    std::vector<std::vector<double> > m_necache, m_npcache;

    const bool m_hasnlo;

    const bool m_hasrandoms;

    const bool m_compress;

    int m_ncache, m_events, m_offset, m_nmax;

    size_t m_neprops, m_npprops, m_nneprops, m_nnpprops;
  };

}// end of namespace LHEH5

#endif
