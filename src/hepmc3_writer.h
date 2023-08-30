#ifndef PEPPER_HEPMC3_WRITER_H
#define PEPPER_HEPMC3_WRITER_H

#include "config.h"
#include "event_writer.h"
#include "sm.h"
#include <array>
#include <memory>
#include <string>

#include "HepMC3/GenRunInfo.h"
#include "HepMC3/WriterAscii.h"

#include "zstr.hpp"

class Hepmc3_writer : public Event_writer {

public:
  Hepmc3_writer(const std::string& filepath, const Settings&);
  Hepmc3_writer(std::ostream&, const Settings&);

  void initialise(const Process&, const Pdf_and_alpha_s&) override;
  void finalise(const MC_result&) override;

  void write_n(const Event_data&, int n, const MC_result&, int n_nonzero,
               int n_trials, const Flavour_process&) override;

  bool prints_zero_events() override { return false; }

private:
  template <class T> void initialise_ascii_writer(T&& out)
  {
    gen_run_info = std::make_shared<HepMC3::GenRunInfo>();
    HepMC3::GenRunInfo::ToolInfo gen_tool_info {PROJECT_NAME, PROJECT_VERSION, ""};
    gen_run_info->tools().push_back(gen_tool_info);
    gen_run_info->set_weight_names({"Weight", "EXTRA__NTrials"});
    ascii_writer = std::make_unique<HepMC3::WriterAscii>(out, gen_run_info);
  }
  std::shared_ptr<HepMC3::GenRunInfo> gen_run_info;
  std::unique_ptr<HepMC3::WriterAscii> ascii_writer;
  std::shared_ptr<HepMC3::GenPdfInfo> gen_pdf_info;
  std::array<Ptcl_num, 2> beams {NO_PTCL, NO_PTCL};
  double e_cms;
  size_t n_written {0};
  bool initialised {false};
  std::string filepath;
  std::ostream* stream {nullptr};
  std::unique_ptr<std::ostream> zstream;
};

#endif
