"""Owner-only final epoch20 PCE-SSCBM reporting; no VAL access before BOTH arms finish."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback
import zipfile

from .method import (ROOT,B_RUN,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,
    setup,config,init_run,Guard,load_train,load_feature_cache,schedule_plan,
    runtime,environment,sources,make_student,assert_frozen,attention_statistics)


def load_final(arm,output,c,source,gate,original,device):
    import torch
    from concept_consistent_reweight.audit import verify_state,state_sha
    model,initial = make_student(c,source,arm,device)
    del initial
    path = output/arm/"model_epoch20.pt"
    require(sha(path) == gate["checkpoint_sha256"][arm],"final PCE checkpoint changed")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
        and packed["adapter_config"] == c["adapter"] and packed["patch_config"] == c["patch"]
        and packed["cache_sha256"] == gate["cache_sha256"]
        and packed["patch_audit_sha256"] == gate["patch_audit_sha256"]
        and packed["schedule_sha256"] == gate["schedule_sha256"]
        and packed["training_source_sha256"] == read_json(output/"RUN.json")["training_source_sha256"],
        "wrong fixed final PCE identity")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4
        and len(packed["local_state_dict"]) == 2 and len(packed["query_state_dict"]) == (1 if arm=="P2" else 0),
        "unexpected original/CLS/local/query state layout")
    for module,key in ((model.core,"state_dict"),(model.adapter,"adapter_state_dict"),
                       (model.local,"local_state_dict"),(model.queries,"query_state_dict")):
        module.load_state_dict(packed[key],strict=True)
        verify_state(module,packed[key])
    verify_state(model.core,original,frozen_only=True)
    require(state_sha(model.state_dict()) == read_json(output/arm/"fixed_TRAIN_attention_audit.json")["final_model_state_sha256"],
        "fixed TRAIN query diagnostics are not from this checkpoint")
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed


def infer_pce_pair(models,rows,c,hD,device,output,report):
    """One streamed official VAL patch forward per image, shared by BOTH final models; no token cache."""
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    from concept_consistent_reweight.audit import state_sha
    from dino_sscbe.method import load_dino
    encoder,meta = load_dino(c,output,device)
    before = state_sha(encoder.state_dict())
    require(not encoder.training and all(not p.requires_grad for p in encoder.parameters())
        and encoder.num_register_tokens == 0 and encoder.patch_size == 14,"wrong/floating official DINO")
    class Images(Dataset):
        def __init__(self):
            self.crop,self.primary,_ = make_views(c)
            self.post = transforms.Compose([
                transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(c["teacher"]["mean"],c["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as stream:
                rgb = self.crop(stream.convert("RGB"))
            return i,self.primary(rgb.copy()),self.post(rgb)
    loader = DataLoader(Images(),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    collected = {arm:{key:[] for key in ("p","logits","attention")} for arm in ("P1","P2")}
    entropies,maxima,image_stats,cosine_sums = {},{},{},{}
    for arm in models:
        entropies[arm],maxima[arm],image_stats[arm],cosine_sums[arm] = [],[],[],None
    patch_records = []
    cls_error = 0.
    inference_seconds = dict(P1=0.,P2=0.)
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,student_images,dino_images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            official = encoder.forward_features(dino_images.to(device))
            require(isinstance(official,dict) and "x_norm_patchtokens" in official
                and "x_norm_clstoken" in official,"official true Patch Tokens unavailable; no fallback")
            tokens,cls = official["x_norm_patchtokens"],official["x_norm_clstoken"]
            require(tokens.shape == (len(ix),256,768) and tokens.dtype == torch.float32
                and not tokens.requires_grad and torch.isfinite(tokens).all() and torch.isfinite(cls).all(),
                "invalid streamed final Patch Tokens")
            reference = torch.from_numpy(hD[ix]).to(device)
            torch.testing.assert_close(cls,reference,atol=3e-5,rtol=1e-5)
            cls_error = max(cls_error,float((cls-reference).abs().max()))
            require(not torch.any((tokens == cls[:,None,:]).all(-1).all(-1)),"broadcast CLS in place of Patch Tokens")
            mean = tokens.double().mean(1)
            cosine = torch.nn.functional.cosine_similarity(mean,cls.double(),dim=-1)
            variance = tokens.double().var(1,unbiased=False).mean(-1)
            for j,index in enumerate(ix):
                patch_records.append(dict(split="VAL_FINAL_ONLY",image_id=rows[index]["image_id"],
                    image_sha256=rows[index]["image_sha256"],class_id=rows[index]["label"],
                    mean_patch_to_CLS_cosine=float(cosine[j]),mean_patch_to_CLS_L2=float((mean[j]-cls[j].double()).norm()),
                    spatial_token_variance=float(variance[j])))
            images = student_images.to(device)
            # Identical tensor object, crop/encoder/roundoff for P1 and P2. Never written to disk.
            for arm,model in models.items():
                torch.cuda.synchronize(device)
                arm_started = time.perf_counter()
                values = model(images,reference,tokens)
                rebuilt = model.core.c2y_model(values["z"].flatten(1))
                torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
                require(values["slots_recomputed"] == 112,"not all original concept slots recomputed")
                for key in collected[arm]:
                    require(torch.isfinite(values[key]).all(),"nonfinite final native/attention output")
                    collected[arm][key].append(values[key].cpu().numpy())
                entropy,maximum,pair_cosine,near,matrix = attention_statistics(values["attention"],arm)
                entropies[arm].append(entropy.cpu().numpy())
                maxima[arm].append(maximum.cpu().numpy())
                if matrix is not None:
                    total = matrix.sum(0).cpu().numpy()
                    cosine_sums[arm] = total if cosine_sums[arm] is None else cosine_sums[arm]+total
                for j,index in enumerate(ix):
                    image_stats[arm].append(dict(model=arm,image_id=rows[index]["image_id"],class_id=rows[index]["label"],
                        mean_normalized_entropy=float(entropy[j].mean()),mean_maximum_patch_mass=float(maximum[j].mean()),
                        mean_off_diagonal_attention_cosine=float(pair_cosine[j]),
                        near_identical_query_pair_fraction=float(near[j]),
                        near_uniform_query_fraction=float((entropy[j]>.99).double().mean()),
                        P1_is_intentionally_uniform_control=(arm=="P1")))
                torch.cuda.synchronize(device)
                inference_seconds[arm] += time.perf_counter()-arm_started
            del official,tokens,cls,reference,images,values
    require(state_sha(encoder.state_dict()) == before == c["dino"]["encoder_state_sha256"]
        and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),"frozen DINO changed in VAL stream")
    predictions,timings,statistics = {},{},{}
    for arm in models:
        values = {key:np.concatenate(v) for key,v in collected[arm].items()}
        predictions[arm] = values
        entropy,maximum = np.concatenate(entropies[arm]),np.concatenate(maxima[arm])
        summary = [dict(model=arm,concept_slot=k if arm=="P2" else "shared",
            normalized_entropy=float(entropy[:,k].mean()),mean_maximum_patch_mass=float(maximum[:,k].mean()),
            near_uniform_image_fraction=float((entropy[:,k]>.99).mean()),
            mean_attention_std_across_images=float(values["attention"][:,k,:].astype(np.float64).std(0).mean()))
            for k in range(entropy.shape[1])]
        statistics[arm] = dict(images=image_stats[arm],concepts=summary,
            mean_pairwise_attention_cosine=cosine_sums[arm]/len(rows) if cosine_sums[arm] is not None else None)
        timings[arm] = dict(native_inference_and_attention_diagnostic_seconds=inference_seconds[arm],
            shared_stream_total_seconds=time.perf_counter()-started,all112_concepts_recomputed_each_batch=True,
            every_batch_logits_rebuilt_only_from_native_z=True,local_fusion512_before_original_fc1000=True,
            shared_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))
    csv_new(report/"VAL_patch_vs_CLS_by_image.csv",patch_records)
    audit = dict(status="COMPLETE_FINAL_ONLY_STREAM_NO_PATCH_CACHE",images=1198,image_forwards=1198,
        views=["primary"],source_key="x_norm_patchtokens",shape_per_image=[256,768],
        official_identity_sha256=c["dino"]["identity_sha256"],weights_sha256=c["dino"]["weights_sha256"],
        encoder_state_sha256=before,frozen_encoder_unchanged=True,CLS_replay_max_abs_error=cls_error,
        exact_same_token_tensor_shared_by_both_arms=True,VAL_patch_tokens_persisted=False,
        diagnostic_csv_sha256=sha(report/"VAL_patch_vs_CLS_by_image.csv"),TEST_opened=False,
        created_only_after_both_epoch20=True,used_for_training_or_selection=False,
        seconds=time.perf_counter()-started,environment=environment(device))
    json_new(report/"VAL_patch_stream_audit.json",audit)
    del encoder
    torch.cuda.empty_cache()
    return predictions,timings,statistics,audit


def val_features(c,rows,labels,output):
    import numpy as np
    path = B_RUN/"evaluation/VAL_DINO_features.npz"
    audit = read_json(B_RUN/"evaluation/VAL_DINO_cache_audit.json")
    require(sha(path) == c["reference_B"]["VAL_cache_sha256"] == audit["cache_sha256"]
        and audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and audit["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
        and audit["created_only_after_all_epoch20_students"] is True
        and audit["used_for_training_or_selection"] is False,"not B's certified final-only VAL feature cache")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],np.asarray([r["image_sha256"] for r in rows]))
        values = data["features"]
    require(values.shape == (1198,768) and values.dtype == np.float32 and np.isfinite(values).all(),"invalid VAL feature cache")
    return values,dict(source=path.relative_to(ROOT).as_posix(),sha256=audit["cache_sha256"],
        current_run_first_read_after_both_P1_P2_epoch20=True,official_identity_sha256=c["dino"]["identity_sha256"],
        reused_from_successful_B=True,new_DINO_forwards=0,TEST_opened=False)


def replay_B(values,rows,labels,c):
    import numpy as np
    path = B_RUN/"evaluation/VAL_predictions.npz"
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["B_logits"].argmax(1),values["logits"].argmax(1))
        np.testing.assert_allclose(data["B_logits"],values["logits"],atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(data["B_p"],values["p"],atol=c["replay_p_atol"],rtol=0)
        maximum = float(np.abs(data["B_logits"]-values["logits"]).max())
    return dict(status="PASS",all1198_B_top1_reproduced=True,maximum_logit_error=maximum,
        B_checkpoint_sha256=c["reference_B"]["checkpoint_sha256"],prior_prediction_file_sha256=sha(path))


def decide(deltas,output):
    lookup = {(r["candidate"],r["reference"]):r for r in deltas}
    two_one,two_b,one_b = lookup[("P2","P1")],lookup[("P2","B")],lookup[("P1","B")]
    task_signal = all(row["Overall_delta_pp"] > 0 and row["Macro_F1_delta_pp"] > 0 for row in (two_one,two_b))
    gradient = read_json(output/"P2/training_audit.json")
    connected = gradient["query_after_local_nonzero_steps"] > 0
    if task_signal and connected:
        verdict = "FIXED_SEED0_PATCH_QUERY_SIGNAL_ONLY_CAPACITY_CONFOUND_REMAINS"
    elif task_signal:
        verdict = "TASK_GAIN_WITHOUT_EFFECTIVE_LEARNED_QUERY_GRADIENT_EVIDENCE"
    elif one_b["Overall_delta_pp"] > 0:
        verdict = "PATCH_MEAN_GAIN_WITHOUT_INDEPENDENT_QUERY_GAIN_STOP"
    else:
        verdict = "NO_SUPPORTED_PATCH_QUERY_GAIN_STOP_NO_SEARCH"
    return dict(verdict=verdict,rule="P2 must exceed BOTH P1 and original B in Overall AND task Macro-F1",
        fixed_before_new_VAL=True,task_signal_over_both_controls=task_signal,
        queries_have_nonzero_gradient_after_local_update=connected,
        ClassLevel_concept_accuracy_declines_vs_B=two_b["ClassLevel_native_concept_accuracy_delta_pp"]<0,
        extra_P2_query_parameters=86016,local_scale=.1,single_seed_only=True,
        attention_diversity_is_not_concept_localization_evidence=True,
        query_capacity_difference_not_controlled_away=True,identical_pretrained_encoder_resources=True,
        no_causal_or_publication_claim=True,no_LR_head_count_residual_scale_or_loss_search=True,no_automatic_followup=True)


def bundle(output,report):
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json",
        "concept_order.json","student_environment.json","BORROWED_TRAIN_cache.json","BORROWED_TRAIN_schedule.json",
        "ALL_TRAINING_COMPLETE.json","FINAL_EVALUATION_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    for arm in ("P1","P2"):
        paths += [output/arm/name for name in ("initialization_and_scope.json","training_audit.json","parameter_audit.json",
            "zero_adapter_C0_replay.json","gradient_and_freeze_audit.json","epoch_curves.csv","batch_receipts.csv","TRAIN_200_class_exposures.csv",
            "fixed_TRAIN_attention_audit.json","fixed_TRAIN_attention_images.csv","fixed_TRAIN_attention_concepts.csv")]
    paths += [output/"patch_cache/cache_audit.json",output/"patch_cache/patch_vs_CLS_by_image.csv"]
    paths += [p for p in report.rglob("*") if p.is_file() and p.suffix in {".md",".json",".csv",".py"}
              and p.name != "bundle_input_sha256.json"]
    target = output/"PCE_SSCBM_SEED0_RESULTS_LITE.zip"
    require(not target.exists(),"result archive already exists")
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = report/"bundle_input_sha256.json"
    if manifest.exists():
        require(read_json(manifest) == identities,"bundle inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    temporary = output/("PCE_SSCBM_SEED0_RESULTS_LITE.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in paths:
            packed.write(path,path.relative_to(output).as_posix())
    temporary.rename(target)
    receipt = dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size)
    if (output/"RESULT_ARCHIVE.json").exists():
        require(read_json(output/"RESULT_ARCHIVE.json") == receipt,"rebuilt archive differs from its prior receipt")
    else:
        json_new(output/"RESULT_ARCHIVE.json",receipt)
    return target


def write_brief(report,metrics,deltas,verdict):
    lines = ["# PCE-SSCBM fixed Seed0 results","","Decision: **"+verdict["verdict"]+"**.","",
        "| Model | Overall % | Task Macro-F1 % | Balanced % | Worst % | ClassConcept % | Concept Macro-F1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [100*row[k] for k in ("Overall","Macro_F1","Balanced","Worst","ClassLevel_native_concept_accuracy","ClassLevel_native_concept_macro_F1")]
        lines.append("| "+row["model"]+" | "+" | ".join(f"{v:.4f}" for v in values)+" |")
    lines += ["","| Comparison | Overall pp | Task Macro-F1 pp | ClassConcept pp | Corrected | Added errors | Net |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
                     f'{row["ClassLevel_native_concept_accuracy_delta_pp"]:.4f} | {row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["",verdict["rule"],
        "Successful B early CLS768->512 residual is preserved. Every local residual enters in512 dimensions BEFORE the original frozen512->1000 FC.",
        "P1 uses mean final-layer Patch Tokens; P2 uses112 scaled dot-product trainable queries and one shared768->512 map. The local map is zero initialized; fixed residual scale=.1.",
        "Actual final norm x_norm_patchtokens are extracted from the SAME official frozen ViT-B/14,256x768 per actual crop/flip. They are not broadcast CLS, random tokens or a reversed unflipped token grid.",
        "P2 has86016 more query parameters than P1 and more FC/map/attention computation; this capacity/compute difference is not controlled away.",
        "TRAIN patch caching requires9592 image forwards shared by P1/P2. VAL1198 primary patch forwards are streamed once to both arms only after fixed epoch20; VAL Patch Tokens are never cached.",
        "Attention entropy, query-pair cosine, query vectors and spatial Token variance are numerical diagnostics; no spatially verified concept localization or independent semantic information claim follows.",
        "All logits pass native z112x32 and original3584->200 c2y. Continuous contexts still carry visual information; probability-only semantic faithfulness is not established.",
        "Concept metrics are PREPROCESSED CLASS-LEVEL; no VAL concept labels supervise queries. No image-level Oracle or intervention is reported.",
        "Full VAL1198 is primary. Known TRAIN3340/VAL3310 byte duplication has separate1197 sensitivity.",
        "If P2 cannot beat both controls, stop without LR/head-count/residual-scale search. One StageA Seed0 is not independent-seed confirmation.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def execute(output,c,source,device_name,report_tag):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import infer,task_metrics,concept_metrics,verify_c0_replay,compare
    from dino_sscbe.evaluate import load_final as load_unchanged_B,infer_adapter
    from .train import finish_gate
    guard = Guard(c,source,output)
    train_rows,train_labels,_,_,names = load_train(c,source,guard,output)
    _,cache_audit = load_feature_cache(output,c,train_rows,train_labels)
    _,schedule_audit = schedule_plan(output,c)
    require(finish_gate(output,c,cache_audit["cache_sha256"],schedule_audit["sha256"]),"finish both P1/P2 epoch20 before any VAL access")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    complete = output/"FINAL_EVALUATION_COMPLETE.json"
    if complete.exists():
        done = read_json(complete)
        report = output/done["report_directory"]
        require(sha(report/"evaluation_audit.json") == done["evaluation_audit_sha256"]
                and sha(report/"decision.json") == done["decision_sha256"],"completed report changed")
        target = output/"PCE_SSCBM_SEED0_RESULTS_LITE.zip"
        if target.exists():
            require(sha(target) == read_json(output/"RESULT_ARCHIVE.json")["sha256"],"result archive changed")
        else:
            target = bundle(output,report)
        print("REUSE_COMPLETE_EVALUATION additional_VAL_forwards=0",flush=True)
        print("RETURN_FILE",target,flush=True)
        return
    require(report_tag and len(report_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in report_tag),
            "simple report-tag required")
    report = output/report_tag
    require(not report.exists(),"report exists; output-only repair may use new --report-tag")
    report.mkdir()
    snapshot = report/"evaluation_source_snapshot"
    snapshot.mkdir()
    for filename in ("evaluate.py","README_RUN_BY_OWNER.md"):
        with (snapshot/filename).open("xb") as stream:
            stream.write((ROOT/"pce_sscbm"/filename).read_bytes())
    device = runtime(device_name)
    require(environment(device) == read_json(output/"student_environment.json")
            == read_json(B_RUN/"student_environment.json"),"current/P1/P2/B environment changed")
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    features,feature_audit = val_features(c,rows,labels,output)
    c0,original = restore_clean(c,source,0,device)
    predictions,scores,concept_scores,perclass,timing,checkpoints,matrices = {},{},{},{},{},{},{}
    metrics,classes,concept_details,images,sensitivity = [],[],[],[],[]
    bconfig = read_json(ROOT/"dino_sscbe/protocol.json")
    bgate = read_json(B_RUN/"ALL_TRAINING_COMPLETE.json")
    require(bgate["checkpoint_sha256"]["B"] == c["reference_B"]["checkpoint_sha256"],"old B completion marker mismatch")
    keep = ids != "3310"
    started = time.perf_counter()
    attention_images,attention_concepts,attention_cosines,query_rows = [],[],{},[]
    joint_models,joint_packed = {},{}
    for arm in ("P1","P2"):
        joint_models[arm],joint_packed[arm] = load_final(arm,output,c,source,gate,original,device)
    joint_predictions,joint_timing,joint_attention,patch_audit = infer_pce_pair(
        joint_models,rows,c,features,device,output,report)
    for arm,model in joint_models.items():
        packed = joint_packed[arm]
        for module,key in ((model.core,"state_dict"),(model.adapter,"adapter_state_dict"),
            (model.local,"local_state_dict"),(model.queries,"query_state_dict")):
            verify_state(module,packed[key])
        attention_images.extend(joint_attention[arm]["images"])
        attention_concepts.extend(joint_attention[arm]["concepts"])
        if joint_attention[arm]["mean_pairwise_attention_cosine"] is not None:
            attention_cosines[arm] = joint_attention[arm]["mean_pairwise_attention_cosine"]
        if arm == "P2":
            vectors = model.queries["vectors"].detach().double()
            normalized = torch.nn.functional.normalize(vectors,dim=-1)
            qcos = (normalized@normalized.T).cpu().numpy()
            attention_cosines["query_vector_cosine"] = qcos
            norms = vectors.norm(dim=-1).cpu().numpy()
            query_rows.extend(dict(concept_slot=k,query_L2_norm=float(norms[k]),
                mean_other_query_cosine=float((qcos[k].sum()-qcos[k,k])/111)) for k in range(112))
    del joint_models,joint_packed,model,packed
    torch.cuda.empty_cache()
    for name in ("C0","F0","B","P1","P2"):
        packed = None
        if name == "C0":
            model = c0
            predictions[name],timing[name] = infer(model,rows,c,device,verify_every_batch=True)
            verify_c0_replay(predictions[name],rows,c,source,report)
            verify_state(c0,original)
            checkpoint_path,checkpoint_sha = source["checkpoint"],source["checkpoint_sha256"]
        elif name == "F0":
            model,initial = restore_clean(c,source,0,device)
            del initial
            path = ROOT/c["historical_F0"]["checkpoint"]
            packed = torch.load(path,map_location="cpu",weights_only=True)
            require(sha(path) == c["historical_F0"]["checkpoint_sha256"]
                and packed["protocol"] == c["historical_F0"]["protocol"] and packed["arm"] == "F0"
                and packed["epoch"] == 20 and packed["global_step"] == 1500 and packed["seed"] == 0
                and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],"not certified ordinary F0")
            model.load_state_dict(packed["state_dict"],strict=True)
            verify_state(model,original,frozen_only=True)
            model.eval().requires_grad_(False)
            assert_frozen_modes(model,teacher=True)
            predictions[name],timing[name] = infer(model,rows,c,device)
            verify_state(model,packed["state_dict"])
            checkpoint_path,checkpoint_sha = c["historical_F0"]["checkpoint"],sha(path)
        elif name == "B":
            model,packed = load_unchanged_B("B",B_RUN,bconfig,source,bgate,original,device)
            checkpoint_path,checkpoint_sha = c["reference_B"]["checkpoint"],c["reference_B"]["checkpoint_sha256"]
            predictions[name],timing[name] = infer_adapter(model,rows,c,features,device)
            verify_state(model.core,packed["state_dict"])
            verify_state(model.adapter,packed["adapter_state_dict"])
            json_new(report/"unchanged_B_replay.json",replay_B(predictions[name],rows,labels,c))
        else:
            predictions[name],timing[name] = joint_predictions[name],joint_timing[name]
            checkpoint_path = (output/name/"model_epoch20.pt").relative_to(ROOT).as_posix()
            checkpoint_sha = gate["checkpoint_sha256"][name]
        values = predictions[name]
        scores[name],perclass[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],details = concept_metrics(values["p"],truth)
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_native_concept_macro_F1=concept_scores[name]["macro_F1"]))
        for row in perclass[name]:
            subset = labels == row["class_id"]
            classes.append(dict(model=name,class_name=names[row["class_id"]],
                ClassLevel_native_concept_accuracy=float(((values["p"][subset]>=.5) == truth[subset].astype(bool)).mean()),**row))
        concept_details.extend(dict(model=name,annotation_scope="preprocessed_CLASS_level_VAL_reporting_only",**row) for row in details)
        images.extend(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),physical_key=row["physical_key"],
            prediction=int(values["logits"][i].argmax()),correct=bool(values["logits"][i].argmax() == labels[i]),
            ClassLevel_native_concept_accuracy=float(((values["p"][i]>=.5) == truth[i].astype(bool)).mean()))
            for i,row in enumerate(rows))
        sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
        sub_concept,_ = concept_metrics(values["p"][keep],truth[keep])
        sensitivity.append(dict(model=name,excluded_VAL_image_id="3310",
            **{k:v for k,v in sub.items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=sub_concept["accuracy"],ClassLevel_native_concept_macro_F1=sub_concept["macro_F1"]))
        checkpoints[name] = dict(path=checkpoint_path,sha256=checkpoint_sha,strict=True)
        if name in ("F0","B"):
            del model,packed
            torch.cuda.empty_cache()
        print("FIXED_FINAL_VAL_COMPLETE",name,"1198 images",flush=True)
    verify_state(c0,original)
    del c0
    torch.cuda.empty_cache()
    deltas,changes,class_changes,concept_changes = [],[],[],[]
    for candidate,reference in (("P2","P1"),("P2","B"),("P1","B"),("P2","F0"),("P1","F0")):
        delta,details = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_native_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
        deltas.append(delta)
        changes.extend(details)
        for cls in range(200):
            new,old = perclass[candidate][cls],perclass[reference][cls]
            class_changes.append(dict(candidate=candidate,reference=reference,class_id=cls,class_name=names[cls],
                accuracy_delta_pp=100*(new["accuracy"]-old["accuracy"]),F1_delta_pp=100*(new["F1"]-old["F1"]),
                net_corrected=new["correct"]-old["correct"]))
        old = (predictions[reference]["p"]>=.5) == truth.astype(bool)
        new = (predictions[candidate]["p"]>=.5) == truth.astype(bool)
        corrected,worsened = ~old & new,old & ~new
        concept_changes.extend(dict(candidate=candidate,reference=reference,image_id=row["image_id"],
            corrected_concepts=int(corrected[i].sum()),worsened_concepts=int(worsened[i].sum()),
            net_corrected_concepts=int(corrected[i].sum()-worsened[i].sum())) for i,row in enumerate(rows))
    verdict = decide(deltas,output)
    csv_new(report/"metrics.csv",metrics)
    csv_new(report/"paired_deltas.csv",deltas)
    csv_new(report/"paired_image_changes.csv",changes)
    csv_new(report/"VAL_image_predictions.csv",images)
    csv_new(report/"all_200_class_metrics.csv",classes)
    csv_new(report/"all_200_class_deltas.csv",class_changes)
    csv_new(report/"ClassLevel_all_112_native_concept_metrics.csv",concept_details)
    csv_new(report/"ClassLevel_concept_image_changes.csv",concept_changes)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    parameters = {arm:read_json(output/arm/"parameter_audit.json") for arm in ("P1","P2")}
    require(parameters["P1"]["original_core_total"] == parameters["P2"]["original_core_total"]
        and parameters["P1"]["original_native_trainable"] == parameters["P2"]["original_native_trainable"],"native capacity mismatch")
    parameter_rows = []
    for name in ("F0","B","P1","P2"):
        new_count = 0 if name=="F0" else 395264 if name=="B" else c["parameter_counts"][name+"_total_new"]
        native_count = parameters["P1"]["original_native_trainable"]
        parameter_rows.append(dict(model=name,early_CLS_adapter=0 if name=="F0" else 395264,
            local_map_parameters=393728 if name in ("P1","P2") else 0,
            query_parameters=86016 if name=="P2" else 0,total_trainable=native_count+new_count,
            total_student_parameters=parameters["P1"]["original_core_total"]+new_count,
            frozen_encoder_identity_shared=True,epochs=20,optimizer_updates=1500))
    csv_new(report/"model_parameter_comparison.csv",parameter_rows)
    csv_new(report/"VAL_attention_by_image.csv",attention_images)
    csv_new(report/"VAL_attention_by_concept.csv",attention_concepts)
    csv_new(report/"query_parameter_diagnostics.csv",query_rows)
    npz_new(report/"attention_query_cosines.npz",**attention_cosines)
    image_pairs = [row for row in attention_images if row["model"]=="P2"]
    json_new(report/"attention_collapse_diagnostic.json",dict(
        status="NUMERICAL_DIAGNOSTIC_ONLY",mean_pairwise_attention_cosine=float(np.mean([r["mean_off_diagonal_attention_cosine"] for r in image_pairs])),
        mean_near_identical_pair_fraction=float(np.mean([r["near_identical_query_pair_fraction"] for r in image_pairs])),
        mean_near_uniform_query_fraction=float(np.mean([r["near_uniform_query_fraction"] for r in image_pairs])),
        cosine_threshold=.99,near_uniform_normalized_entropy_threshold=.99,
        thresholds_not_used_for_training_selection_or_tuning=True,no_concept_spatial_GT_used=True,
        attention_maps_are_not_validated_concept_localization=True))
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{name+"_"+key:v for name,values in predictions.items() for key,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"borrowed_final_VAL_cache_audit.json",feature_audit)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    json_new(report/"native_logits_path_audit.json",dict(
        B_early="frozen_ResNet_pool512 + original_B_CLS_Linear768_to512(LayerNorm(hD))",
        local="actual_final_layer_patch_tokens256x768 -> P1_mean / P2_112_query_scaled_dot_softmax -> shared_zero_init_Linear768_to512",
        fusion="fused512_k=B_early+.1*local512_k -> original_frozen_fc512_to1000 for this concept",
        final="all112 original context/probability generators -> positive/negative32D -> z112x32 -> original_c2y3584_to200",
        local_1000D_injection=False,all_logits_from_native_z_only=True,no_post_concept_visual_shortcut=True,
        FC_weights_frozen_but_input_gradient_live=True,official_encoder_frozen=True,
        continuous_contexts_still_carry_visual_information=True,probability_only_semantic_bottleneck_proven=False))
    json_new(report/"decision.json",verdict)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,checkpoints=checkpoints,
        all_P1_P2_epoch20_before_VAL=True,B_code_weights_reports_unchanged=True,
        VAL_patch_stream_audit=patch_audit,extra_VAL_DINO_image_forwards=1198,
        exact_B_TRAIN_views_CLS_schedule_and_1500_update_budget=True,shared_OFFICIAL_DINO_identity=True,
        extra_P2_query_parameters=86016,TRAIN_U_concept_GT_used=0,TEST_opened=False,
        VAL_concepts_only_for_final_class_metrics=True,no_VAL_supervision_for_attention=True,
        no_best_epoch_or_hyperparameter_search=True,
        evaluation_source_sha256=sources(),timing=timing,seconds=time.perf_counter()-started,
        access_violations=guard.events))
    write_brief(report,metrics,deltas,verdict)
    json_new(complete,dict(status="COMPLETE",report_directory=report_tag,
        evaluation_audit_sha256=sha(report/"evaluation_audit.json"),decision_sha256=sha(report/"decision.json")))
    target = bundle(output,report)
    print("DECISION",verdict["verdict"],flush=True)
    print("RESULT_DIRECTORY",report,flush=True)
    print("RETURN_FILE",target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",default="pce_sscbm/runs/seed0")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--report-tag",default="evaluation",help="failed-export output-only repair; no retraining or tuning")
    args = parser.parse_args()
    output = setup(run_dir=args.run_dir)
    try:
        c,source = config()
        init_run(output,c)
        execute(output,c,source,args.device,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_evaluation_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),training_resumed=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
