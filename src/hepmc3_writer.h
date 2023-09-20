#ifndef PEPPER_HEPMC3_WRITER_H
#define PEPPER_HEPMC3_WRITER_H

#include "config.h"
#include "event_writer.h"
#include "sm.h"

#include <array>
#include <cassert>
#include <memory>
#include <string>

#include "HepMC3/GenRunInfo.h"
#include "HepMC3/LHEF.h"
#include "HepMC3/WriterAscii.h"

#include "zstr.hpp"

// TODO: There is no advantage seemingly in letting this class
// take care of both the HepMC3 and the LHEF output. So we should disentangle
// them to simplfiy things, and create a separate Lhef_writer class.

class Hepmc3_writer : public Event_writer {

public:
  Hepmc3_writer(const std::string& filepath, const Settings&,
                const SM_parameters&);
  Hepmc3_writer(std::ostream&, const Settings&, const SM_parameters&);

  void initialise(const Process&, const Pdf_and_alpha_s&) override;
  void finalise(const MC_result&) override;

  void write_n(const Event_data&, int n, const MC_result&, int n_nonzero,
               int n_trials, const Process&, Rng&) override;

  bool prints_leading_colour_information() const override
  {
    return leading_colour_flow_output_enabled;
  }

private:
  template <class T> void initialise_ascii_writer(T&& out)
  {
    gen_run_info = std::make_shared<HepMC3::GenRunInfo>();
    HepMC3::GenRunInfo::ToolInfo gen_tool_info {PROJECT_NAME, PROJECT_VERSION, ""};
    gen_run_info->tools().push_back(gen_tool_info);
    gen_run_info->set_weight_names({"Weight", "EXTRA__NTrials"});
    ascii_writer = std::make_unique<HepMC3::WriterAscii>(out, gen_run_info);
  }
  template <class T> void initialise_lhef_writer(T&& out)
  {
    lhef_writer = std::make_unique<LHEF::Writer>(out);
    std::vector<LHEF::XMLTag*> tags = LHEF::XMLTag::findXMLTags(
        "<generator name='" PROJECT_NAME "' version='" PROJECT_VERSION "'/>");
    assert(!tags.empty());
    lhef_writer->heprup.generators.push_back(LHEF::Generator {*tags[0]});
    LHEF::XMLTag::deleteAll(tags);
  }

  void ascii_write_n(const Event_data&, int n, const MC_result&, int n_nonzero,
                     int n_trials, const Process&, Rng&);
  void lhef_write_n(const Event_data&, int n, const MC_result&, int n_nonzero,
                    int n_trials, const Process&, Rng&);

  std::shared_ptr<HepMC3::GenRunInfo> gen_run_info;
  std::unique_ptr<HepMC3::WriterAscii> ascii_writer;
  std::unique_ptr<LHEF::Writer> lhef_writer;
  std::shared_ptr<HepMC3::GenPdfInfo> gen_pdf_info;

  std::array<Ptcl_num, 2> beams {NO_PTCL, NO_PTCL};
  bool unweighting_disabled;
  bool lhef_enabled;
  bool leading_colour_flow_output_enabled;
  std::vector<int> colours;
  std::vector<int> anticolours;
  double e_cms;
  double ew_alpha;
  size_t n_written {0};
  bool initialised {false};

  std::string filepath;
  std::ostream* stream {nullptr};
  std::unique_ptr<std::ostream> zstream;
};

#endif
