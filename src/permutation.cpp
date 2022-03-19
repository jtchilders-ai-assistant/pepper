#include "permutation.h"
#include "dyck_permutation.h"
#include "math.h"
#include "print.h"
#include "process.h"

#include <numeric>
#include <queue>
#include <stack>

Permutations::Permutations(const Process& proc):
  perm_size {proc.n_ptcl()}
{
  std::vector<std::vector<int>> dyck_arrays =
      generate_dyck_arrays(proc.n_gluons(), proc.n_quark_pairs());

  const int n_perm {proc.n_perm()};
  permutations.resize(n_perm * dyck_arrays[0].size());
  signs.resize(n_perm);

  auto perm_from_base_dyck {permutation_from_base_dyck(proc)};
  auto perm_to_base_dyck {revert_permutation(perm_from_base_dyck)};
  auto _base_dyck {base_dyck(proc, perm_from_base_dyck)};
  auto _flavour_base_dyck {flavour_base_dyck(proc, perm_from_base_dyck)};

  int j {0}, k {0};
  for (const auto& dyck_array : dyck_arrays) {
    auto base_to_current_dyck_perm = get_permutation(_base_dyck, dyck_array);
    // Permute flavoured dyck word accordingly
    std::vector<int> flavour_dyck_array(perm_size, -1);
    for (int i {0}; i < perm_size; ++i) {
      flavour_dyck_array[base_to_current_dyck_perm[i]] = _flavour_base_dyck[i];
    }
    // Iterate over permutations within each dyck word.
    Dyck_permutator dyck_permutator {perm_size, proc.n_quark_pairs(), dyck_array,
                                     flavour_dyck_array};
    do {
      auto quark_pair_and_gluon_perm = dyck_permutator.current();
      auto permuted_indizes = concatenate_permutations(
          perm_to_base_dyck,
          base_to_current_dyck_perm,
                                   quark_pair_and_gluon_perm);
      VAR(permuted_indizes);
      for (int i {0}; i < perm_size; ++i, ++j) {
        permutations[j] = permuted_indizes[i];
      }

      // Calculate sign for permutation beginning at base dyck word
      std::vector<int> combined(perm_size, -1);
      for (int i(0); i < perm_size; ++i) {
        combined[quark_pair_and_gluon_perm[base_to_current_dyck_perm[i]]] = i;
      }
      int nswaps = 0;
      while (true) {
        int rswaps = 0;
        int tswaps = 0;
        for (int id(0); id < perm_size - 1; ++id) {
          if (combined[id] > combined[id + 1]) {
            std::swap(combined[id], combined[id + 1]);
            tswaps++;
            if (_base_dyck[combined[id]] != 0 &&
                _base_dyck[combined[id + 1]] != 0)
              rswaps++; // only add sign for spinor swap
          }
        }
        if (tswaps == 0)
          break;
        else
          nswaps += rswaps;
      }
      signs[k++] = (1 - 2 * (nswaps % 2));
    } while (dyck_permutator.advance());
  } // end permutation loop
}

std::vector<int> base_dyck(const Process& proc,
                           const std::vector<int>& perm_from_base_dyck)
{
  std::vector<int> dyck;
  std::stack<int> quark_labels;
  const int n {proc.n_ptcl()};
  for (int i {0}, quark_label {0}; i < n; ++i) {
    int ptcl {proc.particle_all_outgoing(perm_from_base_dyck[i])};
    if (ptcl == 0) {
      dyck.push_back(0);
    }
    else if (ptcl > 0) {
      quark_label++;
      quark_labels.push(quark_label);
      dyck.push_back(quark_label);
    }
    else {
      dyck.push_back(-quark_labels.top());
      quark_labels.pop();
    }
  }
  return dyck;
}

std::vector<int> flavour_base_dyck(const Process& proc,
                                   const std::vector<int>& perm_from_base_dyck)
{
  std::vector<int> dyck;
  const int n {proc.n_ptcl()};
  for (int i {0}; i < n; ++i) {
    dyck.push_back(proc.particle_all_outgoing(perm_from_base_dyck[i]));
  }
  return dyck;
}

std::vector<int> permutation_from_base_dyck(const Process& proc)
{
  std::vector<int> perm;
  std::map<int, int> n_flavour_pairs = proc.n_flavour_pairs();
  const int n {proc.n_ptcl()};
  for (int i {0}; i < n; ++i) {
    if (proc[i] == 0) {
      // Gluons are at the beginning of the base Dyck word, right behind the
      // conjugated "outer" quark pair, which we insert below.
      perm.push_back(i);
    }
  }
  bool did_order_front {false};
  // iterate flavours
  for (const auto& kv : n_flavour_pairs) {
    int quark_idx {0}, antiquark_idx {0};
    // iterate pairs of given flavour
    for (int i {0}; i < kv.second; ++i) {
      // find next quark of the given flavour
      int idx {quark_idx};
      for (; idx < n; ++idx)
        if (kv.first == proc.particle_all_outgoing(idx))
          break;
      if (did_order_front) {
        perm.insert(perm.end(), idx);
      }
      else {
        perm.insert(perm.begin(), idx);
      }
      quark_idx = idx + 1;
      // find next anti-quark of the given flavour
      idx = antiquark_idx;
      for (; idx < n; ++idx)
        if (-kv.first == proc.particle_all_outgoing(idx))
          break;
      if (did_order_front) {
        perm.insert(perm.end(), idx);
      }
      else {
        perm.insert(perm.begin() + 1, idx);
      }
      antiquark_idx = idx + 1;
      did_order_front = true;
    }
  }
  return perm;
}

std::vector<std::vector<int>> generate_dyck_arrays(int n_gluons,
                                                   int n_quark_pairs)
{
  const int n = n_gluons + 2 * n_quark_pairs;

  // Generate quark dyck words (if any)
  std::vector<std::vector<int>> quark_dyck_arrays;
  if (n_quark_pairs < 2) {
    // If we have less than two quark pairs to begin with, we will not have
    // any inner quarks to build dyck words with.
    quark_dyck_arrays.emplace_back();
  }
  else {

    // Prepare iteration over integer dyck words.
    const int four_to_the_k {1 << 2 * (n_quark_pairs - 1)};
    const int last_word {four_to_the_k - (1 << (n_quark_pairs - 1))};
    const int first_word {2 * (four_to_the_k - 1) / 3};

    // Iterate over integer words, translating them to quark dyck words.
    for (int word {first_word}; word <= last_word;
         word = next_dyck_word(word)) {
      std::vector<int> word_bits = fill_bits(2 * (n_quark_pairs - 1), word);
      quark_dyck_arrays.push_back({});
      std::queue<int> quarks;
      for (int q {2}; q < 2 + (n_quark_pairs - 1); ++q)
        quarks.push(q);
      std::stack<int> anti_quarks;
      for (int i {0}; i < 2 * (n_quark_pairs - 1); ++i) {
        quark_dyck_arrays.back().resize((n_quark_pairs - 1) * 2);
        if (word_bits[i]) {
          // close, i.e. anti-quark
          quark_dyck_arrays.back()[i] = -anti_quarks.top();
          anti_quarks.pop();
        }
        else {
          // open, i.e. quark
          quark_dyck_arrays.back()[i] = quarks.front();
          anti_quarks.push(quarks.front());
          quarks.pop();
        }
      }
    }
  }

  // Now mix in gluons, they can be anywhere within or around the quark dyck
  // word. Use the stars and bars algorithm to find all ways to put the gluons
  // between the quarks, where the n - 2k gluons are the "Stars" and and the 2k
  // quarks are the "Bars".
  Stars_and_bars_vec orderings;
  if (n_quark_pairs == 0) {
    // no quarks at all, so 2 gluons will be on outside instead; hence we can
    // only permute n - 2 inner gluons
    orderings.emplace_back(Stars_and_bars(n - 2, Star_or_bar::Star));
  }
  else {
    generate_stars_bars_arrangements(n - 2 * n_quark_pairs,
                                     2 * n_quark_pairs - 2, orderings);
  }
  std::vector<std::vector<int>> dyck_arrays;
  for (const auto& quark_dyck_array : quark_dyck_arrays) {
    for (const auto& ordering : orderings) {
      dyck_arrays.emplace_back();
      for (int i {0}, j {0}; i < n - 2; ++i) {
        dyck_arrays.back().resize(n - 2);
        if (ordering[i] == Star_or_bar::Bar) {
          dyck_arrays.back()[i] = quark_dyck_array[j];
          j++;
        }
        else {
          dyck_arrays.back()[i] = 0;
        }
      }
    }
  }

  // Lastly, add outer fermion or gluon pair.
  for (auto& array : dyck_arrays) {
    if (n_quark_pairs > 0) {
      array.insert(array.begin(), 1);
      array.insert(array.begin() + 1, -1);
    }
    else {
      array.insert(array.begin(), 0);
      array.push_back(0);
    }
  }

  return dyck_arrays;
}

// Cf. https://arxiv.org/pdf/1602.06426.pdf
// also for correct first/last dyck word used at caller side
int next_dyck_word(int w)
{
  const int a = w & -w;
  const int b = w + a;
  int c = w ^ b;
  c = (c / a >> 2) + 1;
  c = ((c * c - 1) & 0xaaaaaaaaaaaaaaaa) | b;
  return c;
}

// Cf. https://stackoverflow.com/a/2249738
std::vector<int> fill_bits(int n, int word)
{
  assert(word >= 0);
  std::vector<int> ret;
  for (int i {0}; i < n; ++i)
    ret.push_back((word & (1 << i)) >> i);
  return ret;
}

std::vector<int> get_permutation(const std::vector<int>& from,
                                 const std::vector<int>& to)
{
  std::vector<int> perm;
  auto gluon_it {to.cbegin()};
  for (auto letter : from) {
    if (letter == 0) {
      gluon_it = std::find(gluon_it, to.cend(), letter);
      perm.push_back(std::distance(to.cbegin(), gluon_it));
      gluon_it++;
    }
    else {
      auto it = std::find(to.cbegin(), to.cend(), letter);
      perm.push_back(std::distance(to.cbegin(), it));
    }
  }
  return perm;
}

std::vector<int> revert_permutation(const std::vector<int>& perm)
{
  const size_t n {perm.size()};
  std::vector<int> rperm(n);
  for (size_t i {0}; i < n; ++i) {
    rperm[perm[i]] = i;
  }
  return rperm;
}

std::vector<int> concatenate_permutations(const std::vector<int>& a,
                                          const std::vector<int>& b,
                                          const std::vector<int>& c)
{
  size_t size {a.size()};
  std::vector<int> combined(size, -1);
  for (size_t i {0}; i < size; ++i) {
    combined[c[b[a[i]]]] = i;
  }
  return combined;
}
