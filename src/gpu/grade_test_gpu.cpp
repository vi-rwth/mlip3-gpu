/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   GPU extrapolation grades (mtpr_grade via MLMTPR_cuda) against the CPU: compares the gradients of
 *   the site energies (CalcSiteEnergyGrads vs AnyLocalMLIP::CalcSiteEnergyGrad) and of the energies
 *   (CalcEnergyGrad), and the grades of CfgSampling::Grade (per configuration and per neighborhood) of
 *   MLMTPR_cuda and MLMTPR, then times both. A potential without selection state gets one by selecting
 *   on the first half of the configurations (by neighborhoods, or by configurations with mode cfg);
 *   the grades are then those of the second half.
 *
 *   Usage:  grade_test_gpu <potential> <configs> [tol] [nbh|cfg]
 *   tol: relative tolerance of the grades (1e-8 by default; the gradients use 1e-11). The grades
 *   amplify round-off by the conditioning of the selected set.
 *   Build (after ./configure --gpu && make libinterface):
 *     g++ -O2 -std=c++11 -DMLIP_CUDA -I<cuda>/include src/gpu/grade_test_gpu.cpp lib/lib_mlip_interface.a \
 *         -L<cuda>/lib64 -lcudart <BLAS libraries of the configuration> -o grade_test_gpu
 */
#include "mtpr_cuda_pot.h"
#include "../cfg_sampling.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [tol] [nbh|cfg]\n", argv[0]); return 2; }
    const std::string pot = argv[1];
    const double tol = argc > 3 ? std::atof(argv[3]) : 1e-8;
    const bool cfg_mode = argc > 4 && std::string(argv[4]) == "cfg";
    MLMTPR cpu(pot);
    MLMTPR_cuda gpu(pot);
    if (!gpu.GpuActive()) { std::printf("FAIL: no GPU\n"); return 1; }
    const int nc = cpu.CoeffCount();
    std::vector<Configuration> set = LoadCfgs(argv[2]);
    for (Configuration& cfg : set) cfg.InitNbhs(cpu.CutOff());
    bool ok = true;

    // 1. gradients of the site energies
    double row_err = 0.0, ene_err = 0.0;
    long nrows = 0;
    std::vector<double> ref(nc), eg_gpu, eg_cpu;
    for (Configuration& cfg : set) {
        gpu.CalcEnergyGrad(cfg, eg_gpu);
        cpu.CalcEnergyGrad(cfg, eg_cpu);
        double escale = 0.0;
        for (int k = 0; k < nc; k++) escale = std::max(escale, std::fabs(eg_cpu[k]));
        for (int k = 0; k < nc; k++)
            ene_err = std::max(ene_err, std::fabs(eg_gpu[k] - eg_cpu[k]) / std::max(escale, 1e-300));
        std::vector<double> rows(cfg.nbhs.size() * (size_t)nc);
        gpu.CalcSiteEnergyGrads(cfg, rows.data());
        for (size_t s = 0; s < cfg.nbhs.size(); s++, nrows++) {
            cpu.CalcSiteEnergyGrad(cfg.nbhs[s], ref);
            double scale = 0.0;
            for (int k = 0; k < nc; k++) scale = std::max(scale, std::fabs(ref[k]));
            for (int k = 0; k < nc; k++)
                row_err = std::max(row_err, std::fabs(rows[s * nc + k] - ref[k]) / std::max(scale, 1e-300));
        }
    }
    std::printf("gradients: %ld sites x %d coefficients, max relative error %.3e (energies %.3e)\n",
                nrows, nc, row_err, ene_err);
    ok = ok && row_err <= 1e-11 && ene_err <= 1e-11;

    // 2. grades: CPU and GPU samplers with the same selection state
    Settings st;
    st["threshold_save"] = "0"; st["threshold_break"] = "0"; st["add_grade_feature"] = "true"; st["log"] = "";
    std::unique_ptr<CfgSampling> s_cpu, s_gpu;
    size_t first = 0;
    try {
        s_cpu.reset(new CfgSampling(&cpu, pot, st));
        s_gpu.reset(new CfgSampling(&gpu, pot, st));
    } catch (MlipException& e) {
        if (e.message != "No selection data provided with MLIP") throw;
        Settings ss;
        ss["site_en_weight"] = cfg_mode ? "0" : "1"; ss["energy_weight"] = cfg_mode ? "1" : "0"; ss["log"] = "";
        CfgSelection sel(&cpu, ss);
        first = set.size() / 2;
        for (size_t i = 0; i < first; i++) { Configuration c = set[i]; sel.AddForSelection(c); }
        sel.Select();
        std::printf("no selection state: selected by %s on %zu configurations\n",
                    cfg_mode ? "configurations" : "neighborhoods", first);
        s_cpu.reset(new CfgSampling(sel, st));
        s_gpu.reset(new CfgSampling(sel, st));
        s_gpu->p_mlip = &gpu;
    }
    if (s_cpu->MV_frc_cmpnts_weight != 0 || s_cpu->MV_str_cmpnts_weight != 0)
        std::printf("note: the selection has force or stress weights; their gradients use the CPU\n");
    if (s_cpu->MV_nbh_cmpnts_weight != 0 && s_cpu->MV_ene_cmpnts_weight == 0 &&
        s_cpu->MV_frc_cmpnts_weight == 0 && s_cpu->MV_str_cmpnts_weight == 0) {
        std::vector<double> g;
        Configuration c = set[first];
        if (!gpu.CalcNbhGrades(c, s_gpu->maxvol.InvA(), s_gpu->maxvol.InvAId(), g)) {
            std::printf("FAIL: the GPU grades are not available\n");
            return 1;
        }
    }

    double cfg_err = 0.0, nbh_err = 0.0, t_cpu = 0.0, t_gpu = 0.0;
    for (size_t i = first; i < set.size(); i++) {
        Configuration c1 = set[i], c2 = set[i];
        double t0 = now();
        const double g1 = s_cpu->Grade(c1);
        double t1 = now();
        const double g2 = s_gpu->Grade(c2);
        double t2 = now();
        t_cpu += t1 - t0;
        t_gpu += t2 - t1;
        cfg_err = std::max(cfg_err, std::fabs(g1 - g2) / std::max(g1, 1e-300));
        if (c1.has_nbh_grades())
            for (int a = 0; a < c1.size(); a++)
                nbh_err = std::max(nbh_err, std::fabs(c1.nbh_grades(a) - c2.nbh_grades(a)) /
                                            std::max(c1.nbh_grades(a), 1e-300));
        std::printf("  cfg %zu: %d atoms, grade CPU %.10g GPU %.10g\n", i, c1.size(), g1, g2);
    }
    std::printf("grades: max relative error per configuration %.3e, per neighborhood %.3e\n", cfg_err, nbh_err);
    std::printf("time: CPU %.3f s, GPU %.3f s (first GPU call includes setup)\n", t_cpu, t_gpu);
    ok = ok && cfg_err <= tol && nbh_err <= tol;

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
