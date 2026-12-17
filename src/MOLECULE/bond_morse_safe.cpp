/* ----------------------------------------------------------------------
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
------------------------------------------------------------------------- */

#include "bond_morse_safe.h"

#include "atom.h"
#include "force.h"
#include "neighbor.h"

#include <cmath>

using namespace LAMMPS_NS;

/* ----------------------------------------------------------------------
   All coefficient storage/IO (allocate, coeff, equilibrium_distance,
   write_restart, read_restart, write_data, extract) is inherited
   unchanged from BondMorse -- this style adds no new parameters.
   Only the functional form for r > r0 + ln(2)/alpha differs, so only
   compute(), single() and born_matrix() are overridden below.
------------------------------------------------------------------------- */

BondMorseSafe::BondMorseSafe(LAMMPS *_lmp) : BondMorse(_lmp) {}

/* ---------------------------------------------------------------------- */

void BondMorseSafe::compute(int eflag, int vflag)
{
  int i1, i2, n, type;
  double delx, dely, delz, ebond, fbond;
  double rsq, r, dr, ralpha;
  double dr_s, dx, dEdr;

  ebond = 0.0;
  ev_init(eflag, vflag);

  double **x = atom->x;
  double **f = atom->f;
  int **bondlist = neighbor->bondlist;
  int nbondlist = neighbor->nbondlist;
  int nlocal = atom->nlocal;
  int newton_bond = force->newton_bond;

  for (n = 0; n < nbondlist; n++) {
    i1 = bondlist[n][0];
    i2 = bondlist[n][1];
    type = bondlist[n][2];

    delx = x[i1][0] - x[i2][0];
    dely = x[i1][1] - x[i2][1];
    delz = x[i1][2] - x[i2][2];

    rsq = delx * delx + dely * dely + delz * delz;
    r = sqrt(rsq);
    dr = r - r0[type];

    // inflection point of the plain Morse potential: dr_s = ln(2)/alpha
    // (the point where d^2E/dr^2 = 0, i.e. the restoring force is max
    // and starts to weaken beyond it -- root cause of "ripping")

    dr_s = log(2.0) / alpha[type];

    if (dr <= dr_s) {

      // unmodified Morse branch (identical to bond_style morse)

      ralpha = exp(-alpha[type] * dr);
      if (eflag) ebond = d0[type] * (1 - ralpha) * (1 - ralpha);
      dEdr = 2.0 * d0[type] * alpha[type] * (1 - ralpha) * ralpha;

    } else {

      // harmonic safety branch, C1-matched to the Morse curve at dr_s:
      //   E(dr_s)     = d0/4
      //   dE/dr(dr_s) = d0*alpha/2
      // spring constant reuses the Morse well curvature k = 2*d0*alpha^2
      // (no extra parameter), so E = d0/4 + (d0*alpha/2)*dx + d0*alpha^2*dx^2

      dx = dr - dr_s;
      if (eflag)
        ebond = 0.25 * d0[type] + 0.5 * d0[type] * alpha[type] * dx +
            d0[type] * alpha[type] * alpha[type] * dx * dx;
      dEdr = 0.5 * d0[type] * alpha[type] + 2.0 * d0[type] * alpha[type] * alpha[type] * dx;
    }

    fbond = (r > 0.0) ? -dEdr / r : 0.0;

    // apply force to each of 2 atoms

    if (newton_bond || i1 < nlocal) {
      f[i1][0] += delx * fbond;
      f[i1][1] += dely * fbond;
      f[i1][2] += delz * fbond;
    }

    if (newton_bond || i2 < nlocal) {
      f[i2][0] -= delx * fbond;
      f[i2][1] -= dely * fbond;
      f[i2][2] -= delz * fbond;
    }

    if (evflag) ev_tally(i1, i2, nlocal, newton_bond, ebond, fbond, delx, dely, delz);
  }
}

/* ---------------------------------------------------------------------- */

double BondMorseSafe::single(int type, double rsq, int /*i*/, int /*j*/, double &fforce)
{
  double r = sqrt(rsq);
  double dr = r - r0[type];
  double dr_s = log(2.0) / alpha[type];
  double ebond, dEdr;

  if (dr <= dr_s) {
    double ralpha = exp(-alpha[type] * dr);
    ebond = d0[type] * (1 - ralpha) * (1 - ralpha);
    dEdr = 2.0 * d0[type] * alpha[type] * (1 - ralpha) * ralpha;
  } else {
    double dx = dr - dr_s;
    ebond = 0.25 * d0[type] + 0.5 * d0[type] * alpha[type] * dx +
        d0[type] * alpha[type] * alpha[type] * dx * dx;
    dEdr = 0.5 * d0[type] * alpha[type] + 2.0 * d0[type] * alpha[type] * alpha[type] * dx;
  }

  fforce = (r > 0.0) ? -dEdr / r : 0.0;
  return ebond;
}

/* ---------------------------------------------------------------------- */

void BondMorseSafe::born_matrix(int type, double rsq, int /*i*/, int /*j*/, double &du, double &du2)
{
  double r = sqrt(rsq);
  double dr = r - r0[type];
  double dr_s = log(2.0) / alpha[type];

  if (dr <= dr_s) {
    double ralpha = exp(-alpha[type] * dr);
    du = 2.0 * d0[type] * alpha[type] * (1.0 - ralpha) * ralpha;
    du2 = -2.0 * d0[type] * alpha[type] * alpha[type] * (1.0 - 2.0 * ralpha) * ralpha;
  } else {
    double dx = dr - dr_s;
    du = 0.5 * d0[type] * alpha[type] + 2.0 * d0[type] * alpha[type] * alpha[type] * dx;
    du2 = 2.0 * d0[type] * alpha[type] * alpha[type];    // constant harmonic curvature
  }
}
