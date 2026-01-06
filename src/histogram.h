/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_HISTOGRAM_H
#define PEPPER_HISTOGRAM_H

#ifdef __CUDACC__
#define PEPPER_DISABLE_BOOST_HISTOGRAM_ARGUMENT_CHECKS 1
#endif

#include <boost/histogram.hpp>

// adapted from
// https://www.boost.org/doc/libs/master/libs/histogram/doc/html/histogram/getting_started.html#histogram.getting_started.making_classes_that_hold_histogr
namespace detail {
using Weight_histogram_axes_t = std::tuple<boost::histogram::axis::regular<
    double, boost::histogram::axis::transform::log>>;
}
using Weight_histogram = boost::histogram::histogram<detail::Weight_histogram_axes_t>;

inline Weight_histogram make_weight_histogram()
{
  using namespace boost::histogram;
  return make_histogram(
      axis::regular<double, axis::transform::log> {100, 1.0e-4, 1.0e6});
}

#endif
