/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Production GPU-backed MLMTPR. Builds flat tables, uploads them to the
 *   device once at construction (with cudaSetDevice(rank % deviceCount)), and overrides
 *   CalcEFS to evaluate all neighborhoods of a configuration on the GPU. Neighbor vectors
 *   are sent as (atom index, lattice shift) and rebuilt from positions on the device;
 *   forces/stresses are scattered on the device. If some neighbor vector is not a lattice
 *   translate of the position difference, that call uses explicit vectors instead.
 *   Selected at runtime by the "mlip:gpu" setting; only compiled into libinterface-gpu.
 *   The coefficient gradients of active learning also run on the device (mtpr_grade() in
 *   mtpr_cuda_train.h): CalcNbhGrades (grades by neighborhoods, CfgSampling), CalcSiteEnergyGrads
 *   (rows by neighborhoods, CfgSelection) and CalcEnergyGrad (selection by configurations).
 *   MLIP_GPU_GRADE=0 keeps them on the CPU.
 */
#ifndef MLIP_GPU_MTPR_CUDA_POT_H
#define MLIP_GPU_MTPR_CUDA_POT_H

#include "../mtpr.h"
#include "mtpr_cuda.h"
#include <string>
#include <vector>

struct MtprCudaTrain;

class MLMTPR_cuda : public MLMTPR
{
public:
    //! fp32: FP32 within the site on the device (mtpr_cuda_upload) and in the CPU evaluator that
    //! takes over after a device failure (MLMTPR::SetInferencePrecision); inference only.
    explicit MLMTPR_cuda(const std::string& fnm, bool fp32 = false);
    ~MLMTPR_cuda() override;

    void CalcEFS(Configuration& cfg) override;

    //! After a device failure the ordinary CPU direct path remains available.
    bool CalcEFSLammps(int inum, int nall, const int* ilist, const int* numneigh,
                       int* const* firstneigh, double* const* x, const int* types,
                       double** f, double& en, double* stresses, double* site_en) override
    {
        return dev_ == nullptr && MLMTPR::CalcEFSLammps(inum, nall, ilist, numneigh,
                                                       firstneigh, x, types, f, en, stresses, site_en);
    }

    //! Gradients of the site energies of all neighborhoods (CfgSelection by neighborhoods), their
    //! extrapolation grades (CfgSampling) and the gradient of the energy (selection by configurations)
    //! on the device; the inherited CPU code where it does not apply.
    void CalcSiteEnergyGrads(Configuration& cfg, double* out_se_grads) override;
    bool CalcNbhGrades(Configuration& cfg, double* invA, unsigned long long invA_id,
                       std::vector<double>& out_grades) override;
    void CalcEnergyGrad(Configuration& cfg, std::vector<double>& out_energy_grad) override;

    bool GpuActive() const { return dev_ != nullptr; }
    const MtprFlatPot& flat_pot() const { return flat_; }

    //! Direct LAMMPS path (bypasses Configuration/Neighborhood construction): takes the
    //! raw full neighbor list, filters by cutoff on the device and writes energy, forces
    //! (added to f, local + ghost atoms), stresses and optionally site energies exactly
    //! like MLIP_CalcCfgForLammps does. Returns false without touching the outputs if it
    //! cannot handle the call (an atom type absent from the potential); the caller then
    //! uses the regular path. list_unchanged: the list (ilist, numneigh, firstneigh and the
    //! atom indices in it) is the one of the previous call, as between two neighbor list
    //! builds of LAMMPS; it is then not copied to the device again.
    bool CalcLammps(int inum, int nall, const int* ilist, const int* numneigh,
                    int* const* firstneigh, const double* lattice, double* const* x,
                    const int* types, double** f, double& en, double* stresses,
                    double* site_en, bool list_unchanged = false);

private:
    void DisableGpu(const std::string& why);
    void SelectDevice();
    bool CalcLammpsGpu(int inum, int nall, const int* ilist, const int* numneigh,
                       int* const* firstneigh, const double* lattice, double* const* x,
                       const int* types, double** f, double& en, double* stresses,
                       double* site_en, bool list_unchanged);
    //! Positions-mode evaluation; returns false (with nothing changed in cfg) if some
    //! neighbor vector cannot be expressed as (pos[n] + lattice shift) - pos[c].
    bool CalcEFS_positions(Configuration& cfg);
    //! Explicit neighbor vectors, per-neighbor derivatives scattered on the host.
    void CalcEFS_explicit(Configuration& cfg);
    //! mtpr_grade() for the neighborhoods of cfg; false (outputs undefined) if the CPU is to do it.
    bool GradeGpu(Configuration& cfg, double* invA, unsigned long long invA_id, double* grades, double* rows,
                  double* energy_grad = nullptr);
    void DisableGrade(const std::string& why);

    MtprCudaPot* dev_ = nullptr;
    int device_ = 0;
    MtprFlatPot flat_{};
    std::vector<int> flat_aib_, flat_ait_, flat_amm_;
    std::vector<int> atype_;        // relative type per atom, -1 if not in the potential
    std::vector<int> ltype_map_;    // LAMMPS type - 1 -> relative type (-1 if absent)
    bool warned_explicit_ = false;
    int  chunks_ = 0;               // pipeline chunks per call; 0 = automatic
    bool timing_ = false;           // MLIP_GPU_TIMING=1: per-call host timing on stderr
    bool list_reuse_ = true;        // MLIP_GPU_LIST_REUSE=0: send the LAMMPS list on every call
    MtprCudaTrain* grade_ = nullptr; // device state of mtpr_grade(), created at the first use
    bool grade_gpu_ = true;         // MLIP_GPU_GRADE=0 or a failure: gradients and grades on the CPU
    std::vector<int> g_off_, g_stype_, g_ntype_;            // host batch of mtpr_grade()
    std::vector<double> g_vx_, g_vy_, g_vz_, g_dist_;
};

#endif // MLIP_GPU_MTPR_CUDA_POT_H
