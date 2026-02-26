/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.

   RUB CMC Group R. Schmid 2026
   
   Derived from fix_reaxff_bonds
   -> Instead of writing the bondorder text file the bonds and nond orders are
      written to an already opened mfp5 file (trajectory of requested stage)
      This is needed for th findR postprocessing of reactrive trajectories.


------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(reaxff/bonds/mfp5,FixReaxFFBondsMFP5);
// clang-format on
#else

#ifndef LMP_FIX_REAXC_BONDS_MFP5_H
#define LMP_FIX_REAXC_BONDS_MFP5_H

#include "fix.h"
#include "hdf5.h"

namespace LAMMPS_NS {

class FixReaxFFBondsMFP5 : public Fix {
 public:
  FixReaxFFBondsMFP5(class LAMMPS *, int, char **);
  ~FixReaxFFBondsMFP5() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void end_of_step() override;

 protected:
  int nmax, compressed, multifile, padflag;
  int *numneigh;
  tagint **neighid;
  double **abo;
  FILE *fp;
  std::string stagename;
  bool first_flag;
  hid_t hdf5id;
  hid_t stage_group, traj_group;
  hid_t bondtab_dset, bondord_dset;

  void allocate();
  void destroy();
  virtual void Output_ReaxFF_Bonds();
  int FindBond();
  void PassBuffer(double *, int &);
  void RecvBuffer(double *, int, int, int, int);
  int append_data(hid_t, int, double *);
  int append_data_int(hid_t, int, int *);
  int modify_param(int, char **) override;
  double memory_usage() override;

  struct _reax_list *lists;
  class PairReaxFF *reaxff;
  class NeighList *list;

  //RS -> for writing reaxff bond info to mfp5 file
  int    *bondtab;
  double *bondord;
  int     nbondmax;
};
}    // namespace LAMMPS_NS

#endif
#endif
