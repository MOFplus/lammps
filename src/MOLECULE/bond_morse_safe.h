/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: derived from bond_morse.cpp (Jeff Greathouse, SNL)

   "Safe" Morse bond: identical to bond_style morse for r <= r0 + ln(2)/alpha
   (the Morse inflection point). Beyond that point the potential is
   continued as a harmonic penalty (C1-continuous: matched value and
   slope), so the restoring force keeps growing instead of vanishing at
   large separation. No additional coefficients are introduced -- the
   switch point and the harmonic force constant are both derived from the
   existing d0, alpha, r0 parameters. Prevents artificial bond "ripping"
   at large excursions for low-D0 Morse bonds. True dissociation is no
   longer possible with this style.
------------------------------------------------------------------------- */

#ifdef BOND_CLASS
// clang-format off
BondStyle(morse/safe,BondMorseSafe);
// clang-format on
#else

#ifndef LMP_BOND_MORSE_SAFE_H
#define LMP_BOND_MORSE_SAFE_H

#include "bond_morse.h"

namespace LAMMPS_NS {

class BondMorseSafe : public BondMorse {
 public:
  BondMorseSafe(class LAMMPS *);
  void compute(int, int) override;
  double single(int, double, int, int, double &) override;
  void born_matrix(int, double, int, int, double &, double &) override;
};

}    // namespace LAMMPS_NS

#endif
#endif
