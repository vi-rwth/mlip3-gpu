/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   This file contributors: Evgeny Podryabinkin
 */

#include "cfg_sampling.h"
#include <sstream>
#include <cmath>
#include <numeric>
#include <algorithm>


using namespace std;


const char* CfgSampling::tagname = {"sample"};


CfgSampling::CfgSampling(const CfgSelection& selector, const Settings& _settings) :
    CfgSelection(selector)
{
    InitSettings();
    ApplySettings(_settings);
    PrintSettings();

    if (cfg_added_count > 0)
        ERROR("Selection object has configurations accumulated for selection but not selected");

    if (threshold_sample < 0.0)
        ERROR("Invalid threshold specified");

    if (!slct_log.empty() &&
        slct_log != "stdout" &&
        slct_log != "stderr")
        slct_log += mpi.fnm_ending;

    // clean output files
    if (!slct_log.empty() && slct_log!="stdout" && slct_log!="stderr")
        ofstream ofs(slct_log);

    if (!sampled_cfgs_fnm.empty())
    {
        { ofstream ofs(sampled_cfgs_fnm); }
        { ofstream ofs(sampled_cfgs_fnm + mpi.fnm_ending); }
        remove(sampled_cfgs_fnm.c_str());
        remove((sampled_cfgs_fnm + mpi.fnm_ending).c_str());
    }

    SetTagLogStream("sample", slct_log);
}

CfgSampling::CfgSampling(AnyLocalMLIP* _p_mlip, 
                         std::string load_state_from, 
                         const Settings & settings)
{
    p_mlip = _p_mlip;

    if (!load_state_from.empty())
        Load(load_state_from);

    InitSettings();
    ApplySettings(settings);
    PrintSettings();

    if (threshold_sample < 0.0)
        ERROR("Invalid threshold specified");

    if (!slct_log.empty() &&
        slct_log != "stdout" &&
        slct_log != "stderr")
        slct_log += mpi.fnm_ending;
    
    // clean output files
    if (!slct_log.empty() && slct_log!="stdout" && slct_log!="stderr")
        ofstream ofs(slct_log);

    if (!sampled_cfgs_fnm.empty())
    {
        { ofstream ofs(sampled_cfgs_fnm); }
        { ofstream ofs(sampled_cfgs_fnm + mpi.fnm_ending); }
        remove(sampled_cfgs_fnm.c_str());
        remove((sampled_cfgs_fnm + mpi.fnm_ending).c_str());
    }

    SetTagLogStream("sample", slct_log);
}

CfgSampling::~CfgSampling()
{
}

double CfgSampling::Grade(Neighborhood& nbh)
{
    if (MV_ene_cmpnts_weight != 0.0 &&
        MV_nbh_cmpnts_weight != 1.0 &&
        MV_frc_cmpnts_weight != 0.0 &&
        MV_str_cmpnts_weight != 0.0)
        ERROR("An attempt of inapropriate calculation of neighborhood grade detected");

    if (nbh.count > 0)
    {
        vector<double> tmp(p_mlip->CoeffCount());
        p_mlip->CalcSiteEnergyGrad(nbh, tmp);
        memcpy(&maxvol.B(0, 0), &tmp[0], tmp.size()*sizeof(double));
        maxvol.B.resize(0, p_mlip->CoeffCount());

        return maxvol.CalcSwapGrade();
    }
    else
        return 0.0;
}

double CfgSampling::Grade(Configuration& cfg)
{
    if (cfg.nbh_cutoff != p_mlip->CutOff())
        cfg.InitNbhs(p_mlip->CutOff());

    if (cfg_added_count > 0)
    {
        Warning("Performing multiple selection prior to selection of single configuration");
        Select();
    }

#ifdef MLIP_DEBUG
    if (cfg_added_count != 0 ||
        cfgs_queue.size() != 0 ||
        maxvol.B.size1 != 0 ||
        eqn2cfg_links.size() != p_mlip->CoeffCount())
        ERROR("Inconsistent state detected");
#endif // MLIP_DEBUG

    double max_local_grade, max_global_grade, max_grade;

    vector<double> grades;
    // Selection by neighborhoods only: the MLIP may evaluate the grades itself (GPU MTP), without maxvol.B
    if (cfg.nbhs.size() != 0 && MV_nbh_cmpnts_weight != 0 &&
        MV_ene_cmpnts_weight == 0 && MV_frc_cmpnts_weight == 0 && MV_str_cmpnts_weight == 0 &&
        p_mlip->CalcNbhGrades(cfg, maxvol.InvA(), maxvol.InvAId(), grades))
        max_grade = max_local_grade = *max_element(grades.begin(), grades.end());
    else
    {
        PrepareMatrix(cfg);

        if (cfg.nbhs.size() == 0)
            max_grade = max_local_grade = 0.0;
        else if (MV_nbh_cmpnts_weight != 0)
        {
            eqn_counts.resize(cfg.nbhs.size(), 1);
            max_grade = max_local_grade = maxvol.CalcSwapGrade(&eqn_counts, &grades);
        }
        else
            max_grade = max_local_grade = maxvol.CalcSwapGrade();
    }
    cfg_eval_count++;

    if (cfg.is_mpi_splited)
    {
        MPI_Allreduce(&max_local_grade, &max_global_grade, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);

        if (MV_ene_cmpnts_weight!=0 || MV_str_cmpnts_weight!=0)
            max_grade = max_global_grade;
    }

    if (add_grade_to_cfg)
    {
        cfg.features["MV_grade"] = to_string(max_grade);

        if (MV_nbh_cmpnts_weight != 0)
        {
            cfg.has_nbh_grades(true);
            memset(&cfg.nbh_grades(0), 0, cfg.size()*sizeof(double));
            for (int i=0; i<cfg.nbhs.size(); i++)
                cfg.nbh_grades(cfg.nbhs[i].my_ind) = grades[i];
        }
    }

    std::stringstream logstrm1;
    logstrm1 << "Sampling: cfg# " << cfg_eval_count
             << "\tgrade: " << max_grade
             << endl;
    MLP_LOG(tagname, logstrm1.str());

    maxvol.B.resize(0, p_mlip->CoeffCount());

    return max_grade;
}

void CfgSampling::Evaluate(Configuration & cfg)
{
    double max_grade = Grade(cfg);

    if (max_grade > threshold_sample && !sampled_cfgs_fnm.empty())
        if (cfg.is_mpi_splited && (MV_ene_cmpnts_weight!=0 || MV_str_cmpnts_weight!=0))
            cfg.AppendToFile(sampled_cfgs_fnm);
        else
        {
            // Do not use AppendToFile. It involve MPI communication for splitted configuration
            ofstream ofs(sampled_cfgs_fnm + mpi.fnm_ending, ios::binary | ios::app);
            if (mpi.size == 1)
                cfg.Save(ofs);
            else
                cfg.Save(ofs, Configuration::SAVE_GHOST_ATOMS);
        }

    if (threshold_break > threshold_sample)
    {
        if (cfg.is_mpi_splited)
        {
            double max_global_grade;
            MPI_Allreduce(&max_grade, &max_global_grade, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);

            if (max_global_grade > threshold_break)   // break on all processors
            {
                MPI_Barrier(mpi.comm);
                string mess;
                if (max_grade > threshold_break)
                    mess += "Breaking threshold exceeded (MV-grade: "+to_string(max_grade)+") on " +
                    to_string(mpi.rank) + " processor";
                throw MlipException(mess);
            }
        }
        else if (max_grade > threshold_break)                    // break only on the current process (unpredictable behavior when run on >1 cores)
            throw MlipException("Breaking threshold exceeded (MV-grade: "+to_string(max_grade)+")");
    }
}

bool CfgSampling::DirectSupported() const
{
    return MV_frc_cmpnts_weight == 0.0 && MV_str_cmpnts_weight == 0.0 &&
           ((MV_nbh_cmpnts_weight != 0.0) != (MV_ene_cmpnts_weight != 0.0));
}

bool CfgSampling::EvaluateDirect(bool ok, int nbh_count, double grade, const double* egrad, bool splited)
{
    const bool by_cfg = MV_ene_cmpnts_weight != 0.0;
    ok = ok && cfg_added_count == 0 && DirectSupported() && (!by_cfg || egrad != nullptr);

    // max_grade as Grade() returns it; decide: the grade on which the decisions of Evaluate() depend
    // (the maximum over the processes for an MPI-distributed configuration)
    double max_grade = 0.0, decide = 0.0;
    if (!splited)
    {
        if (!ok)
            return false;
        if (nbh_count == 0)
            max_grade = 0.0;
        else if (by_cfg)        // the row of PrepareMatrix() is egrad * weight / scale
            max_grade = grade * fabs(MV_ene_cmpnts_weight) / pow(nbh_count, wgt_scale_power/2.0);
        else
            max_grade = grade;
        decide = max_grade;
    }
    else if (by_cfg)            // the grade of the sum of the processes' gradients, as PrepareMatrix()
    {
        const int n = p_mlip->CoeffCount();
        vector<double> loc(n + 2, 0.0), sum(n + 2, 0.0);
        if (ok)
            memcpy(loc.data(), egrad, n*sizeof(double));
        loc[n] = nbh_count;
        loc[n + 1] = ok ? 0.0 : 1.0;
        MPI_Allreduce(loc.data(), sum.data(), n + 2, MPI_DOUBLE, MPI_SUM, mpi.comm);
        if (sum[n + 1] != 0.0 || sum[n] == 0.0)
            return false;
        const double scale = pow(sum[n], wgt_scale_power/2.0);
        maxvol.B.resize(1, n);
        for (int i=0; i<n; i++)
            maxvol.B(0, i) = sum[i] * (MV_ene_cmpnts_weight / scale);
        max_grade = decide = maxvol.CalcSwapGrade();
        maxvol.B.resize(0, n);
    }
    else                        // by neighborhoods: the local maximum; Evaluate() breaks on the global one
    {
        double loc[2] = { (ok && nbh_count > 0) ? grade : 0.0, ok ? 0.0 : 1.0 }, glob[2];
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_MAX, mpi.comm);
        if (glob[1] != 0.0)
            return false;
        max_grade = loc[0];
        decide = glob[0];
    }

    if ((decide > threshold_sample && !sampled_cfgs_fnm.empty()) ||
        (threshold_break > threshold_sample && decide > threshold_break))
        return false;

    cfg_eval_count++;
    std::stringstream logstrm1;
    logstrm1 << "Sampling: cfg# " << cfg_eval_count
             << "\tgrade: " << max_grade
             << endl;
    MLP_LOG(tagname, logstrm1.str());
    return true;
}
