// clang-format off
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
   Contributing author: Ray Shan (Sandia, tnshan@sandia.gov)

   RUB CMC Group R. Schmid 2026
   
   Derived from fix_reaxff_bonds
   -> Instead of writing the bondorder text file the bonds and nond orders are
      written to an already opened mfp5 file (trajectory of requested stage)
      This is needed for th findR postprocessing of reactrive trajectories.
      
------------------------------------------------------------------------- */

#include "fix_reaxff_bonds_mfp5.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "update.h"
#include "hdf5.h"

#include "pair_reaxff.h"
#include "reaxff_api.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace ReaxFF;

/* ---------------------------------------------------------------------- */

FixReaxFFBondsMFP5::FixReaxFFBondsMFP5(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg), neighid(nullptr), abo(nullptr), fp(nullptr), lists(nullptr),
  reaxff(nullptr), list(nullptr)
{
  
  if (narg != 7) error->all(FLERR, Error::NOPOINTER, "Illegal fix reaxff/bonds/mfp5 command");

  nmax = atom->nmax;
  compressed = 0;
  multifile = 0;
  padflag = 0;
  first_flag = true;
  nbondmax = 0;

  nevery = utils::inumeric(FLERR,arg[3],false,lmp);
  if (nevery <= 0) error->all(FLERR, 3, "Illegal fix reaxff/bonds/mfp5 nevery value {}", nevery);

  hdf5id = (hid_t) utils::bnumeric(FLERR,arg[4],false,lmp);
  if (hdf5id <= 0) error->all(FLERR, 4, "Illegal fix reaxff/bonds/mfp5 hdf5id value {}", hdf5id); 

  stagename = arg[5];

  nbondmax = utils::inumeric(FLERR,arg[6],false,lmp);
  if (nbondmax < 0) error->all(FLERR, 6, "Illegal fix reaxff/bonds/mfp5 nbondmax value {}", nbondmax);
  
  if (atom->tag_consecutive() == 0)
    error->all(FLERR, Error::NOLASTLINE, "Fix reaxff/bonds requires consecutive atom-IDs");

  allocate();
}

/* ---------------------------------------------------------------------- */

FixReaxFFBondsMFP5::~FixReaxFFBondsMFP5()
{
  destroy();

  if (comm->me == 0) {
    //delete hdf5 stuff here but leave the file open
    H5Dclose(bondord_dset);
    H5Dclose(bondtab_dset);
    H5Gclose(traj_group);
    H5Gclose(stage_group);
  }
}

/* ---------------------------------------------------------------------- */

int FixReaxFFBondsMFP5::setmask()
{
  int mask = 0;
  mask |= END_OF_STEP;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::setup(int /*vflag*/)
{
  if (atom->natoms > MAXSMALLINT)
    error->all(FLERR, Error::NOLASTLINE, "Too many atoms for fix {}", style);

  // only print output during setup() at the very beginning
  // to avoid duplicate outputs when using multiple run statements
  if (first_flag) end_of_step();
  first_flag = false;
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::init()
{
  reaxff = dynamic_cast<PairReaxFF *>(force->pair_match("^reax..",0));
  if (reaxff == nullptr)
    error->all(FLERR, Error::NOLASTLINE, "Cannot use fix reaxff/bonds/mfp5 without "
               "pair_style reaxff, reaxff/kk, or reaxff/omp");

  // get hdf5 file access here (on mster node only)
  if (comm->me == 0) {
    stage_group = H5Gopen(hdf5id, stagename.c_str(), H5P_DEFAULT);
    traj_group = H5Gopen(stage_group, "traj", H5P_DEFAULT);
    bondtab_dset = H5Dopen(traj_group, "bondtab", H5P_DEFAULT);
    bondord_dset = H5Dopen(traj_group, "bondord", H5P_DEFAULT);
  }
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::end_of_step()
{
  Output_ReaxFF_Bonds();
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::Output_ReaxFF_Bonds()

{
  int i, j;
  int nbuf, nbuf_local;
  int nlocal_max, numbonds, numbonds_max;
  double *buf;

  int nlocal = atom->nlocal;
  int nlocal_tot = static_cast<int>(atom->natoms);

  if (atom->nmax > nmax) {
    destroy();
    nmax = atom->nmax;
    allocate();
  }

  for (i = 0; i < nmax; i++) {
    numneigh[i] = 0;
    for (j = 0; j < MAXREAXBOND; j++) {
      neighid[i][j] = 0;
      abo[i][j] = 0.0;
    }
  }
  numbonds = FindBond();

  // allocate a temporary buffer for the snapshot info
  MPI_Allreduce(&numbonds,&numbonds_max,1,MPI_INT,MPI_MAX,world);
  MPI_Allreduce(&nlocal,&nlocal_max,1,MPI_INT,MPI_MAX,world);

  nbuf = 1+(numbonds_max*2+10)*nlocal_max;
  memory->create(buf,nbuf,"reaxff/bonds:buf");
  for (i = 0; i < nbuf; i ++) buf[i] = 0.0;

  // Pass information to buffer
  PassBuffer(buf, nbuf_local);

  // Receive information from buffer for output
  RecvBuffer(buf, nbuf, nbuf_local, nlocal_tot, numbonds_max);

  memory->destroy(buf);

}

/* ---------------------------------------------------------------------- */

int FixReaxFFBondsMFP5::FindBond()
{
  int *ilist, i, ii, inum;
  int j, pj, nj;
  tagint jtag;
  double bo_tmp,bo_cut;

  inum = reaxff->list->inum;
  ilist = reaxff->list->ilist;
  bond_data *bo_ij;
  bo_cut = reaxff->api->control->bg_cut;

  tagint *tag = atom->tag;
  int numbonds = 0;

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    nj = 0;

    for (pj = Start_Index(i, reaxff->api->lists); pj < End_Index(i, reaxff->api->lists); ++pj) {
      bo_ij = &(reaxff->api->lists->select.bond_list[pj]);
      j = bo_ij->nbr;
      jtag = tag[j];
      bo_tmp = bo_ij->bo_data.BO;

      if (bo_tmp > bo_cut) {
        neighid[i][nj] = jtag;
        abo[i][nj] = bo_tmp;
        nj ++;
      }
    }
    numneigh[i] = nj;
    if (nj > numbonds) numbonds = nj;
  }
  return numbonds;
}
/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::PassBuffer(double *buf, int &nbuf_local)
{
  int i, j, k, numbonds;
  int nlocal = atom->nlocal;

  j = 2;
  buf[0] = nlocal;
  for (i = 0; i < nlocal; i++) {
    buf[j-1] = atom->tag[i];
    buf[j+0] = atom->type[i];
    buf[j+1] = reaxff->api->workspace->total_bond_order[i];
    buf[j+2] = reaxff->api->workspace->nlp[i];
    buf[j+3] = atom->q[i];
    buf[j+4] = numneigh[i];
    numbonds = std::lround(buf[j+4]);

    for (k = 5; k < 5+numbonds; k++) {
      buf[j+k] = neighid[i][k-5];
    }
    j += (5+numbonds);

    if (atom->molecule == nullptr) buf[j] = 0.0;
    else buf[j] = atom->molecule[i];
    j ++;

    for (k = 0; k < numbonds; k++) {
      buf[j+k] = abo[i][k];
    }
    j += (1+numbonds);
  }
  nbuf_local = j - 1;
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::RecvBuffer(double *buf, int nbuf, int nbuf_local,
                               int natoms, int maxnum)
{
  int i, j, k, itype;
  int inode, nlocal_tmp, numbonds;
  tagint itag,jtag;
  int nlocal = atom->nlocal;
  bigint ntimestep = update->ntimestep;
  double sbotmp, nlptmp, avqtmp;

  double cutof3 = reaxff->api->control->bg_cut;
  MPI_Request irequest, irequest2;

  int bi, nj;

  if (comm->me == 0) {
    for (i = 0; i < nbondmax; i++){
      bondtab[i*2]   = 0;
      bondtab[i*2+1] = 0;
      bondord[i]     = -1.0;
    }
  }

  // this ios pretty hacky since i used the original code that writes to file and crippled it
  // to write only mpf5
  bi = 0;  
  j = 2;
  if (comm->me == 0) {
    for (inode = 0; inode < comm->nprocs; inode ++) {
      if (inode == 0) {
        nlocal_tmp = nlocal;
      } else {
        MPI_Irecv(&buf[0],nbuf,MPI_DOUBLE,inode,0,world,&irequest);
        MPI_Wait(&irequest,MPI_STATUS_IGNORE);
        nlocal_tmp = std::lround(buf[0]);
      }
      j = 2;
      for (i = 0; i < nlocal_tmp; i ++) {
        itag = static_cast<tagint> (buf[j-1]);
        itype = std::lround(buf[j+0]);
        sbotmp = buf[j+1];
        nlptmp = buf[j+2];
        avqtmp = buf[j+3];
        numbonds = std::lround(buf[j+4]);

        for (k = 5; k < 5+numbonds; k++) {
          jtag = static_cast<tagint> (buf[j+k]);
        }
        j += (5+numbonds); // this is a bit weird but the j is the origninal index that needs to be properly
        j ++;              // counted up ... we use nj later as a base for the k loop
        j += (1+numbonds);

        //RS write bonds to bontab/bondord for mfp5 dumping if nbondmax >0
        if (nbondmax > 0) {
          // need to get nj to point to the right entry in buf again
          nj = j - 2 - (2*numbonds);
          for (k = 0; k < numbonds; k++) {
            jtag = static_cast<tagint> (buf[nj+k]);
            // save only if jtag > itag and if bi smaller than nbondmax
            if (jtag > itag && bi<nbondmax){
              bondtab[bi*2]   = itag;
              bondtab[bi*2+1] = jtag;
              bondord[bi]     = buf[nj+1+numbonds+k];
              bi += 1;
            }
          }
        }
      }
    }
    // on head node all communication done. write bondtab and bondord to mfp5 file
    append_data_int(bondtab_dset, 3, bondtab);
    append_data(bondord_dset, 2, bondord);
  } else {
    MPI_Isend(&buf[0],nbuf_local,MPI_DOUBLE,0,0,world,&irequest2);
    MPI_Wait(&irequest2,MPI_STATUS_IGNORE);
  }
}

int FixReaxFFBondsMFP5::append_data(hid_t dset, int rank, double *dump)
{
  herr_t  status;
  hsize_t dims[rank], start[rank], count[rank];
  hid_t   fspace, mspace;
  int i;
  
  fspace = H5Dget_space(dset);
  // get current dims
  H5Sget_simple_extent_dims(fspace, dims, nullptr);
  // increment by one frame
  dims[0] += 1;
  status = H5Dset_extent(dset, dims);
  H5Sclose(fspace);
  if (status<0){
    printf("Extending mfp5 dataset went wrong! status is %d\n", status);
    return -1;
  }
  // Now get fspace again
  fspace = H5Dget_space(dset);
  // create start and offset
  start[0] = dims[0]-1;
  count[0] = 1;
  for (i=1; i<rank; i++) {
    start[i] = 0;
    count[i] = dims[i];
  }
  // select part of file to be writen
  status = H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count, nullptr);
  if (status<0){
    printf("Selecting hyperslab went wrong! status is %d\n", status);
    H5Sclose(fspace);
    return -2;
  }
  // generate a mspace for the data in memory
  mspace = H5Screate_simple(rank-1, dims+1, nullptr);
  // write the data
  status = H5Dwrite(dset, H5T_IEEE_F64LE, mspace, fspace, H5P_DEFAULT, dump);
  // close selections
  H5Sclose(fspace);
  H5Sclose(mspace);
  if (status<0){
    printf("Writing data went wrong! status is %d\n", status);
    return -3;
  }      
return 0;
}

int FixReaxFFBondsMFP5::append_data_int(hid_t dset, int rank, int *dump)
{
  herr_t  status;
  hsize_t dims[rank], start[rank], count[rank];
  hid_t   fspace, mspace;
  int i;
  
  fspace = H5Dget_space(dset);
  // get current dims
  H5Sget_simple_extent_dims(fspace, dims, nullptr);
  // increment by one frame
  dims[0] += 1;
  status = H5Dset_extent(dset, dims);
  H5Sclose(fspace);
  if (status<0){
    printf("Extending mfp5 dataset went wrong! status is %d\n", status);
    return -1;
  }
  // Now get fspace again
  fspace = H5Dget_space(dset);
  // create start and offset
  start[0] = dims[0]-1;
  count[0] = 1;
  for (i=1; i<rank; i++) {
    start[i] = 0;
    count[i] = dims[i];
  }
  // select part of file to be writen
  status = H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count, nullptr);
  if (status<0){
    printf("Selecting hyperslab went wrong! status is %d\n", status);
    H5Sclose(fspace);
    return -2;
  }
  // generate a mspace for the data in memory
  mspace = H5Screate_simple(rank-1, dims+1, nullptr);
  // write the data
  status = H5Dwrite(dset, H5T_STD_I32LE, mspace, fspace, H5P_DEFAULT, dump);
  // close selections
  H5Sclose(fspace);
  H5Sclose(mspace);
  if (status<0){
    printf("Writing data went wrong! status is %d\n", status);
    return -3;
  }      
return 0;
}


/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::destroy()
{
  memory->destroy(abo);
  memory->destroy(neighid);
  memory->destroy(numneigh);
  //RS delete bondtab only on master
  if (comm->me == 0) {
    delete [] bondtab;
    delete [] bondord;
  }
  //RS end
}

/* ---------------------------------------------------------------------- */

void FixReaxFFBondsMFP5::allocate()
{
  memory->create(abo,nmax,MAXREAXBOND,"reaxff/bonds/mfp5:abo");
  memory->create(neighid,nmax,MAXREAXBOND,"reaxff/bonds/mfp5:neighid");
  memory->create(numneigh,nmax,"reaxff/bonds/mfp5:numneigh");
  //RS allocate bondtab only on master 
  if (comm->me==0){
    bondtab = new int[nbondmax*2];
    bondord = new double[nbondmax];
  }
  //RS end
}

/* ---------------------------------------------------------------------- */

int FixReaxFFBondsMFP5::modify_param(int narg, char **arg)
{
  if (strcmp(arg[0], "pad") == 0) {
    if (narg < 2) utils::missing_cmd_args(FLERR, "fix_modify pad", error);
    padflag = utils::inumeric(FLERR, arg[1], false, lmp);
    return 2;
  }
  return 0;
}


/* ---------------------------------------------------------------------- */

double FixReaxFFBondsMFP5::memory_usage()
{
  double bytes;

  bytes = 3.0*nmax*sizeof(double);
  bytes += (double)nmax*sizeof(int);
  bytes += (double)1.0*nmax*MAXREAXBOND*sizeof(double);
  bytes += (double)1.0*nmax*MAXREAXBOND*sizeof(int);

  return bytes;
}
