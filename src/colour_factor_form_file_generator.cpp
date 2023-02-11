#include "colour_factor_form_file_generator.h"
#include "blockgen_legacy/color.h"
#include "blockgen_legacy/form_string.h"
#include "flavour_process.h"
#include "melia_dyck_generator.h"
#include "melia_dyck_permutator.h"
#include "print.h"

//#include "process.h"
//#include "settings.h"
//#include "dyck.h"
//#include "color.h"
//#include "form_string.h"
//#include "message.h"
// using namespace Dyck;
using namespace Color;

#include <fstream>
#include <iostream>
#include <numeric>

Colour_factor_form_file_generator::Colour_factor_form_file_generator(
    const Flavour_process& proc)
{
  // TODO: consider to reduce duplication with Permutations class
  Melia_dyck_generator dyck_gen {proc};
  std::vector<std::vector<int>> dyck_arrays = dyck_gen.generate();

  const int melia_perm_size {proc.n_qcd()};

  auto base_dyck {dyck_gen.base()};
  auto flavour_base_dyck {dyck_gen.flavoured_base()};
  std::vector<int> proc_to_base_dyck_perm = dyck_gen.proc_to_base_perm();

  std::vector<ColorFactor> cfs;
  int n_factor = 0;
  for (const auto& dyck_array : dyck_arrays) {
    auto base_to_current_dyck_perm = dyck_gen.from_base_perm(dyck_array);
    // permute flavoured dyck word accordingly
    std::vector<int> flavour_dyck_array(melia_perm_size, -1);
    for (int i {0}; i < melia_perm_size; ++i) {
      flavour_dyck_array[base_to_current_dyck_perm[i]] = flavour_base_dyck[i];
    }

    Melia_dyck_permutator dyck_permutator {
        melia_perm_size, proc.n_quark_pairs(), dyck_array, flavour_dyck_array};

    ColorFactor base_color_factor = generate_color_factor(
        dyck_array, proc.n_quark_pairs(), melia_perm_size);
    if (Msg::verbosity >= Msg::Verbosity::debug) {
      std::cerr << "  Base color factor (in convential notation):\n";
      for (const auto& term : base_color_factor.terms) {
        std::cerr << "    ";
        printColorTerm(term);
      }
    }

    DEBUG("  Permuted color factors:");
    do {
      auto quark_pair_and_gluon_perm = dyck_permutator.current();
      const auto permuted_indizes =
          concat_perms(proc_to_base_dyck_perm, base_to_current_dyck_perm,
                       quark_pair_and_gluon_perm);

      auto gluon_colors = get_gluon_colors(proc, permuted_indizes);
      auto fermion_colors =
          get_fermion_colors(proc, permuted_indizes, dyck_array);
      auto permuted_cf =
          cf_from_base(base_color_factor, gluon_colors, fermion_colors);
      if (Msg::verbosity >= Msg::Verbosity::debug) {
        std::cerr << "    " << n_factor << ": for permutation ";
        n_factor++;
        for (int i {0}; i < melia_perm_size; ++i)
          std::cerr << permuted_indizes[i];
        std::cerr << " (";
        for (int i {0}; i < melia_perm_size; ++i)
          std::cerr << proc.particle_name(permuted_indizes[i]);
        std::cerr << "):\n";
        for (const auto& term : permuted_cf.terms) {
          std::cerr << "      ";
          printColorTerm(term);
        }
      }
      cfs.push_back(permuted_cf);
    } while (dyck_permutator.advance());
  }

  std::ofstream file;
  std::string process_str = proc.qcd_only_uid();
  file.open("colorfactor_" + process_str + ".frm");
  size_t ncfs = cfs.size();
  file << Form::form_start << std::endl;
  int norm = pow(2, proc.n_quark_pairs()) * pow(3, 2 * proc.n_gluons());
  norm = 1;
  if (melia_perm_size % 2 == 1 && proc.n_quark_pairs() != 0)
    norm = -1;
  for (size_t i(0); i < ncfs; ++i)
    for (size_t j(i); j < ncfs; ++j)
      file << "l C" << i << "d" << j << " = " << norm << " * "
           << FormString(cfs[i], cfs[j], proc.n_quark_pairs() == 0) << ";"
           << std::endl;

  file << "$NC=" << QCD_NC << ";\n";
  file << Form::form_end1;
  for (size_t i(0); i < ncfs; ++i)
    for (size_t j(i); j < ncfs; ++j)
      file << "#write <"
           << "colorfactor_" << process_str + ".dat> \"%E\", C" << i << "d" << j
           << std::endl;

  file << Form::form_end2;
  file.close();
}
