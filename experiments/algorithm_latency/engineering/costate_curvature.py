"""Offline curvature diagnosis of a failed exact-SQP initialization.

No controller, solver, tolerance or measured artifact is modified. The saved
first failed iterate must equal the supplied primal seed before it is used.
Full control condensation is diagnostic algebra, not an online planner kernel.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from experiments.fixed_nmpc import backend as physical


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def spectra(matrix):
    value=(matrix+matrix.T)*.5
    eigenvalues,eigenvectors=np.linalg.eigh(value)
    return {"minimum":float(eigenvalues[0]),"maximum":float(eigenvalues[-1]),
            "negative_directions_below_minus_1e_minus_9":int(np.count_nonzero(eigenvalues < -1e-9)),
            "eigenvalues":eigenvalues.tolist(),"minimum_direction":eigenvectors[:,0].tolist(),
            "maximum_asymmetry":float(np.max(np.abs(matrix-matrix.T)))}


def proposal_costates(directory,sample,controls):
    directory=Path(directory)
    fixtures=[]
    with gzip.open(directory/"fixtures.jsonl.gz","rt") as stream:
        fixtures=[json.loads(line) for line in stream]
    matching=[index for index,row in enumerate(fixtures)
              if row["restored_input_sha256"]==sample["restored_input_sha256"]]
    if not matching:raise ValueError("No exact complete input in saved proposal-costate audit")
    with gzip.open(directory/"observations.jsonl.gz","rt") as stream:
        for line in stream:
            row=json.loads(line)
            if row["fixture"] not in matching:continue
            saved=row["outputs"]["free3_face3_pi1_zero"]
            if not saved["ok"]:raise ValueError("Saved proposal-costate request failed")
            record=saved["result"]["record"]
            selected=next(item for item in record["search_trace"][0]["solved"] if item["N"]==record["T"])
            if not np.array_equal(controls,np.asarray(selected["controls"])):
                raise ValueError("Proposal-costate diagnostic does not use the actual identical primal seed")
            return np.asarray(record["initial_refinement_costates"],dtype=float),{
                "fixture":row["fixture"],"pass":row["pass"],"input_sha256":row["input_sha256"],
                "source_sha256":digest(directory/"observations.jsonl.gz"),
                "fixtures_sha256":digest(directory/"fixtures.jsonl.gz")}
    raise ValueError("No archived proposal-costate response for this exact input")


def diagnose(fixture,failed,acados_source,probe=None):
    import casadi as ca
    if ca.__version__!=physical.CASADI_VERSION:raise ValueError("Use the pinned CasADi version")
    acados_source=Path(acados_source)
    revision=subprocess.check_output(["git","-C",str(acados_source),"rev-parse","HEAD"],text=True).strip()
    if revision!=physical.ACADOS_COMMIT:raise ValueError("Use the pinned acados source for the sign audit")
    sample,answer=read(fixture),read(failed)
    source=sample["source_plan"];N=source["T"];case=physical.case_for(N)
    controls=np.asarray(next(item["controls"] for item in source["search_trace"][0]["solved"] if item["N"]==N))
    first=answer["failed_refinement_attempt"]
    states=np.asarray(first["nominal_states"],dtype=float)
    nonlinear=np.asarray(answer["initial_refinement_costates"],dtype=float)
    if (first["status"]!=4 or first["iterations"]!=1 or
            not np.array_equal(controls,np.asarray(first["raw_controls"])) or states.shape!=(N+1,12) or
            nonlinear.shape!=(N,12)):
        raise ValueError("Need the archived first-QP failure with an unchanged complete primal seed")
    replay=physical.rollout(physical.relative(np.asarray(source["state"]))+physical.GOAL,controls)
    replay_error=float(np.max(np.abs(replay-states)))
    if replay_error>2e-10:raise ValueError("Failed iterate is not the actual initialized nonlinear rollout")
    x,u,step=physical.symbolic_dynamics();pi=ca.SX.sym("pi",12);ux=ca.vertcat(u,x)
    function=ca.Function("seed_curvature_diagnosis",[x,u,pi],
        [ca.jacobian(step,x),ca.jacobian(step,u),ca.hessian(ca.dot(pi,step),ux)[0]])
    base=np.diag(np.r_[case.r,case.q]);terminal=np.diag(case.qf)
    # Z maps the complete control increment to each stage's (du,dx) pair.
    state_map=np.zeros((12,4*N));maps=[];jacobians=[];base_condensed=np.zeros((4*N,4*N))
    for k in range(N):
        A,B,_=map(np.asarray,function(states[k],controls[k],np.zeros(12)))
        select=np.zeros((4,4*N));select[:,4*k:4*k+4]=np.eye(4)
        Z=np.vstack((select,state_map));maps.append(Z);jacobians.append(A)
        base_condensed+=Z.T@base@Z
        state_map=A@state_map+B@select
    base_condensed+=state_map.T@terminal@state_map
    multipliers={"zero":np.zeros_like(nonlinear),"nonlinear":nonlinear,"opposite_sign_diagnostic":-nonlinear}
    proposal_source=None
    if probe is not None:
        proposal,proposal_source=proposal_costates(probe,sample,controls)
        multipliers["affine_qp"]=proposal
    schemes={};matrices={"seed_states":states,"seed_controls":controls,"base_condensed_hessian":base_condensed}
    for label,values in multipliers.items():
        delta=np.zeros_like(base_condensed);stage=[];stationarity=[];relative_rows=[]
        matrices[label+"_costates"]=values
        for k in range(N):
            _,_,D=map(np.asarray,function(states[k],controls[k],values[k]))
            stage.append(spectra(base+D));delta+=maps[k].T@D@maps[k]
            scaled=D/np.sqrt(np.outer(np.diag(base),np.diag(base)))
            relative_rows.append(float(np.max(np.sum(np.abs(scaled),axis=1))))
            if k:stationarity.append(case.q*(states[k]-physical.GOAL)+jacobians[k].T@values[k]-values[k-1])
        terminal_residual=case.qf*(states[-1]-physical.GOAL)-values[-1]
        matrix=base_condensed+delta;matrices[label+"_condensed_hessian"]=matrix
        rho=max(relative_rows)
        schemes[label]={"maximum_absolute_costate":float(np.max(np.abs(values))),
            "maximum_free_state_stationarity":float(np.max(np.abs(stationarity),initial=0)),
            "maximum_terminal_stationarity":float(np.max(np.abs(terminal_residual))),
            "minimum_stage_eigenvalue":min(row["minimum"] for row in stage),
            "stage_index_of_minimum":int(np.argmin([row["minimum"] for row in stage])),
            "stages_with_negative_curvature":sum(row["minimum"] < -1e-9 for row in stage),
            "stage_spectra":stage,"condensed":spectra(matrix),
            "relative_curvature_infinity_bound":rho,
            "conservative_untuned_stage_spd_alpha":1/(1+rho)}
    delta=matrices["nonlinear_condensed_hessian"]-base_condensed
    # Independent chain-rule check: differentiate the complete nonlinear
    # single-shooting objective, rather than assembling stage Hessians.
    step_function=ca.Function("direct_seed_step",[x,u],[step])
    all_controls=ca.MX.sym("all_seed_controls",4*N)
    symbolic_state=ca.DM(states[0]);objective=0
    for k in range(N):
        command=all_controls[4*k:4*k+4]
        error=symbolic_state-ca.DM(physical.GOAL)
        objective+=.5*(ca.dot(error,ca.DM(case.q)*error)+ca.dot(command,ca.DM(case.r)*command))
        symbolic_state=step_function(symbolic_state,command)
    error=symbolic_state-ca.DM(physical.GOAL)
    objective+=.5*ca.dot(error,ca.DM(case.qf)*error)
    direct_hessian=ca.Function("direct_seed_objective_hessian",[all_controls],[ca.hessian(objective,all_controls)[0]])
    direct=np.asarray(direct_hessian(controls.reshape(-1)))
    direct_error=float(np.max(np.abs(direct-matrices["nonlinear_condensed_hessian"])))
    direct_relative=direct_error/max(1.,float(np.max(np.abs(direct))))
    if direct_relative>5e-12:
        raise ValueError("Assembled nonlinear-adjoint Hessian disagrees with independent full-objective differentiation")
    matrices["direct_objective_hessian"]=direct
    diagnostic_scales=[0.,1/16,1/8,1/4,1/2,1.]
    scaling=[{"alpha":alpha,"condensed":spectra(base_condensed+alpha*delta)} for alpha in diagnostic_scales]
    evidence_files=[Path(fixture),Path(failed),Path(__file__),Path(physical.__file__)]
    sign_files=[acados_source/"interfaces/acados_template/acados_template/casadi_function_generation.py",
                acados_source/"acados/ocp_nlp/ocp_nlp_dynamics_disc.c",
                acados_source/"acados/ocp_nlp/ocp_nlp_common.c"]
    return {"schema":1,"role":"offline_failed_initialization_curvature_diagnosis",
        "case_id":sample["case_id"],"cycle":sample["cycle"],"horizon":N,
        "input_sha256":sample["restored_input_sha256"],"failed_exact_status":first["status"],
        "failed_exact_iterations":first["iterations"],"complete_return_iterations":answer["iterations"],
        "complete_return_converged":answer["converged"],"complete_return_residuals":answer["residuals"],
        "primal_seed_complete_control_identity":True,"replayed_seed_state_maximum_error":replay_error,
        "formula":"H_k=diag(r,q)+sum_i pi[k,i]*Hessian_[u,x] f_i; dx0=0; dx(k+1)=A_k dxk+B_k duk; Hcond=sum Zk.T Hk Zk+S_N.T Qf S_N",
        "sign":"Positive dynamics Hessian follows pinned generated dyn_disc_phi_fun_jac_hess. NLP residual is cost_grad-dyn_adj, where dyn_adj=-[B,A].T*pi+incoming pi; hence free-state stationarity is q*e+A.T*pi-incoming pi.",
        "model_scope":"Original discrete dynamics, original unit cost scaling and original motor box. No internal state constraint contributes a missing multiplier term.",
        "schemes":schemes,"proposal_costate_source":proposal_source,
        "independent_full_objective_hessian":{"maximum_absolute_error":direct_error,
            "maximum_error_relative_to_largest_entry":direct_relative,"condensed":spectra(direct)},
        "scale_diagnostic":scaling,
        "scope":"Curvature algebra on the actual saved failed seed; no solver rerun or latency claim. Diagnostic alpha values are not an admitted rule or a selected setting. Near-zero free-state stationarity alone does not imply convexity or a useful SQP seed.",
        "guard_scope":"For D normalized by the positive diagonal stage-cost Hessian, rho=max infinity row sum bounds spectral radius. alpha=1/(1+rho) makes every stage Hessian positive definite in exact arithmetic. This deliberately conservative no-tuning seed blend is only a theoretical option, not implemented or measured; it adds curvature work and may reduce pi nearly to zero.",
        "provenance":{"acados_commit":revision,"casadi":ca.__version__,
            "files":{str(path.resolve()):digest(path) for path in evidence_files+sign_files}}},matrices


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--failed",type=Path,required=True)
    parser.add_argument("--acados-source",type=Path,required=True)
    parser.add_argument("--probe",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    result,matrices=diagnose(args.fixture,args.failed,args.acados_source,args.probe)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    arrays=args.out.with_suffix(".npz")
    if arrays.exists():raise FileExistsError(arrays)
    np.savez_compressed(arrays,**matrices)
    result["matrix_artifact"]={"file":arrays.name,"sha256":digest(arrays)}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({name:{"minimum_stage":row["minimum_stage_eigenvalue"],
        "minimum_condensed":row["condensed"]["minimum"],
        "negative_reduced_directions":row["condensed"]["negative_directions_below_minus_1e_minus_9"],
        "stage_spd_alpha":row["conservative_untuned_stage_spd_alpha"]}
        for name,row in result["schemes"].items()},indent=2))
