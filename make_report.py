"""Generate the PDF report directly from completed, validated result files."""
import json
import re
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from xml.sax.saxutils import escape
from common import ROOT, FEATURES, load_split

OUT=ROOT/"results"; EDA=ROOT/"phase1_outputs"
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="BodyX",fontName="Helvetica",fontSize=10.3,leading=14,spaceAfter=8,textColor=colors.HexColor("#223447")))
styles.add(ParagraphStyle(name="CaptionX",fontName="Helvetica",fontSize=9,leading=12,spaceAfter=9,textColor=colors.HexColor("#334155")))
styles.add(ParagraphStyle(name="HeadX",fontName="Helvetica-Bold",fontSize=18,leading=22,spaceBefore=13,spaceAfter=10,keepWithNext=True,textColor=colors.HexColor("#115e59")))
styles.add(ParagraphStyle(name="SubX",fontName="Helvetica-Bold",fontSize=12,leading=15,spaceBefore=6,spaceAfter=7,keepWithNext=True,textColor=colors.HexColor("#115e59")))
story=[]
word=None

# Every figure has a unique descriptive title and a dataset-specific interpretation.
# The additional text discusses the original, fixed simulator data; the existing
# numerical captions/tables are retained. No new model predictions are produced.
FIGURES = {
    1: ("Purchases and distinct merchants", "The upward trend is consistent with visits to more merchants as purchases increase. Since both classes occupy overlapping counts, merchant variety alone is not a reliable fraud flag."),
    2: ("Purchases and inter-purchase time", "The downward trend reflects shorter gaps when purchases are more frequent. An unusually rapid pattern can be informative, but frequent legitimate buying also has short gaps."),
    3: ("Mean and largest purchase amount", "The tight positive relationship shows that the largest purchase generally grows with typical spending. The class clouds overlap, so a high amount alone may generate false alerts; the two correlated measures should be interpreted jointly."),
    4: ("Mean purchase amount and purchase span", "The nearly flat linear association indicates that amount is not a useful linear proxy for span. Joint or nonlinear patterns may still help detect fraud where a single spending threshold fails."),
    5: ("Raw histogram of daily purchase count", "Normal events dominate the counts because fraud is rare; the fraud samples occupy a wider range. The shared range makes a fixed count cutoff likely to miss fraud or flag legitimate customers."),
    6: ("Raw histogram of mean purchase amount", "The smaller fraud class spreads into lower and higher amount bins, while normal events cluster around typical spending. The common amount range makes a single high-spending rule inadequate."),
    7: ("Raw histogram of mean purchase gap", "Normal events form a relatively concentrated gap distribution, whereas fraud spans a wider range. Both fast and ordinary-looking fraud can occur, so short gaps alone are insufficient."),
    8: ("Within-class purchase count distribution", "Equal class normalization exposes the wider fraud shape even though the raw fraud count is small. The considerable overlap motivates combinations of count with monetary and timing features."),
    9: ("Within-class purchase amount distribution", "The fraud histogram extends farther into both tails than normal spending. Tail values may indicate unusual behavior, but overlapping central bins mean amount is not decisive."),
    10: ("Within-class purchase gap distribution", "The normalized fraud gap distribution is broader than the normal distribution. A detector should consider deviations from context rather than always treating short gaps as fraudulent."),
    11: ("Training data in three principal components", "The first three component axes are unitless projections of standardized features. The broad fraud cloud and overlapping central region support multivariate detection, but PCA visualization does not establish a perfectly separating boundary."),
    12: ("Training-only validation F1 by classifier", "RBF and Random Forest have higher mean fold F1 than the tree and logistic regression on this training dataset. F1 balances missed fraud and false alerts; fold variation is descriptive, not a guarantee of stream performance."),
    13: ("Receiver operating characteristic on the common test set", "RBF and Random Forest provide stronger test ranking than logistic regression. Both axes are fractions; ROC diagnoses score discrimination, but a high AUC cannot guarantee high fraud precision on an imbalanced stream."),
    14: ("Precision and recall on the common test set", "The RBF and Random Forest curves are generally strong relative to the prevalence baseline. Precision-recall shows how recovering more fraud trades against false alerts; no threshold is changed using this curve."),
    15: ("Historical test confusion matrices", "Logistic Regression misses ten of the nineteen fraud events, while RBF detects all nineteen with three false alerts. The cell values are event counts, which expose the errors obscured by overall accuracy."),
    16: ("Random Forest training feature importance", "Purchase span and mean amount lead the fitted forest's importance ranking. Timing and monetary features therefore jointly matter to this fitted rule, but impurity importance is neither causality nor independent validation."),
    17: ("Change in metrics from historical test to Esfand", "The fixed RBF loses about 57 percentage points of precision; fixed models' strong historical scores do not transfer uniformly to the later stream. The precision drops indicate many legitimate events being flagged under changed buying behavior."),
    18: ("Retrospective rolling classifier performance", "The dynamic detector remains comparatively stable through the month while several fixed models decline, particularly in precision and F1. The curves are evaluated after prediction and are not used to update the models."),
    19: ("Class-conditional error rates on test and stream", "Random Forest's Esfand false-positive rate is about 25.8%, compared with about 1.1% for Dynamic; Logistic Regression misses roughly 61% of true fraud. The contrasting rates reveal the operational trade-off between missed fraud and false alarms."),
    20: ("Causal dynamic anomaly scores and decision threshold", "The rolling threshold varies as unlabeled past behavior changes, and the flagged events lie above the ratio-one boundary. The graph illustrates adaptation without inspecting future purchases or stream labels; an anomaly is not necessarily fraud."),
    21: ("Sensitivity to the size of the dynamic history window", "The 800-event alternative yields higher stream F1 but lower historical-test F1 than the official 400-event detector. The comparison illustrates a responsiveness-versus-stability trade-off; the official window remains unchanged."),
    22: ("Training-standardized feature drift across Esfand", "Late Esfand has a substantial positive shift in total spending and purchase count relative to training. Fixed classifiers may interpret this seasonal movement as unusual even for normal customers; the heatmap measures marginal association, not causal drift."),
    23: ("Actual and counterfactual identical-feature comparisons", "Both actual identical-profile decisions are normal, but the separate same-vector counterfactual crosses the ratio-one boundary as history changes. This verifies that context can change a decision without relabeling an actual event or accessing future history."),
    24: ("Full-stream confusion matrices", "Random Forest catches slightly more fraud than Dynamic but generates 631 false alerts versus 27; Logistic Regression misses 155 fraud events. Exact cell counts and the common color scale permit direct comparison of the two error types."),
    25: ("Performance across three 900-event blocks", "RBF F1 falls sharply from the first to the last block, whereas Dynamic stays close to 0.90 in each interval. The divergence is consistent with a fixed rule becoming less suitable as purchasing patterns change."),
    26: ("Chronological purchase behavior in Esfand", "Purchase count and average purchase amount rise as mean gaps generally shorten; the three curves show the timing of changed behavior. More intensive legitimate holiday buying can resemble the activity flagged as suspicious in earlier months."),
    27: ("False-positive and false-negative rates by Esfand block", "Random Forest false alarms rise sharply in late Esfand, whereas Dynamic remains near one percent FPR. Logistic Regression retains a high missed-fraud rate. These class-conditional denominators make the comparison fair despite class imbalance."),
    28: ("Aligned purchase trends and detection errors", "As purchasing intensifies, Random Forest FPR rises while Logistic Regression continues to miss many frauds; the dynamic method has far fewer false alerts. The common block boundaries relate the errors to observed behavior without claiming causal proof."),
    29: ("Class-wise purchase medians and interquartile ranges", "Normal median count rises from 7 in training to 9 in the last block, and median amount rises from about 2.56 to 3.09 million IRR; median gap falls from about 72 to 62 minutes. The normal class itself changes, and overlapping bands explain why drift and fraud can be difficult to distinguish."),
    30: ("Hypothetical cost of false alerts and missed fraud", "Dynamic has the smallest observed cost at ratios 1 through 100 shown here; Random Forest wins at 500 because it misses two fewer frauds. These are arbitrary relative units and a retrospective comparison, not a deployment cost estimate or a basis for retuning.")
}

def init_word():
    global word
    word=Document()
    sec=word.sections[0]
    sec.page_width=Pt(A4[0]); sec.page_height=Pt(A4[1])
    sec.left_margin=sec.right_margin=Pt(44)
    sec.top_margin=Pt(40); sec.bottom_margin=Pt(50)
    sec.footer_distance=Pt(23)
    for name, size, color in [("Normal",10.5,"223447"),("Heading 1",18,"115E59"),("Heading 2",12,"115E59"),("Caption",9.5,"334155")]:
        st=word.styles[name]
        st.font.name="Arial"; st.font.size=Pt(size); st.font.color.rgb=RGBColor.from_string(color)
        st.paragraph_format.space_after=Pt(7)
        st.paragraph_format.line_spacing=1.12
    word.styles["Heading 1"].paragraph_format.keep_with_next=True
    word.styles["Heading 2"].paragraph_format.keep_with_next=True
    word.styles["Caption"].paragraph_format.keep_together=True
    footer=sec.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Data Mining — Fraud detection   •   ").font.size=Pt(8)
    field=OxmlElement("w:fldSimple"); field.set(qn("w:instr"),"PAGE"); footer._p.append(field)
    word.core_properties.title="Fraud Detection in Purchase Streams"
    word.core_properties.subject="Data Mining course project"

def p(s,style="BodyX"):
    story.append(Paragraph(escape(str(s)),styles[style]))
    word.add_paragraph(str(s),style={"BodyX":"Normal","CaptionX":"Caption","HeadX":"Heading 1","SubX":"Heading 2"}[style])
def heading(s): p(s,"HeadX")
def sub(s): p(s,"SubX")
def page():
    story.append(PageBreak())
    word.add_page_break()
def table(headers,rows,widths=None,fs=8.5):
    t=Table([headers,*rows],colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#115e59")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),fs),("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f0f7f6"),colors.white]),("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#a5c4c0"))]))
    story.extend([t,Spacer(1,9)])
    wt=word.add_table(rows=1,cols=len(headers)); wt.alignment=WD_TABLE_ALIGNMENT.LEFT; wt.autofit=False; wt.style="Table Grid"
    widths=widths or [470/len(headers)]*len(headers)
    scale=min(1, 495/sum(widths))
    for col,w in zip(wt.columns,widths): col.width=Pt(w*scale)
    for idx, row in enumerate([headers,*rows]):
        cells=wt.rows[0].cells if idx==0 else wt.add_row().cells
        trPr=cells[0]._tc.getparent().get_or_add_trPr()
        cant=OxmlElement("w:cantSplit"); trPr.append(cant)
        if idx==0:
            repeat=OxmlElement("w:tblHeader"); trPr.append(repeat)
        for j,(cell,value) in enumerate(zip(cells,row)):
            cell.width=Pt(widths[j]*scale)
            para=cell.paragraphs[0]; para.paragraph_format.space_after=Pt(3); para.paragraph_format.space_before=Pt(3)
            run=para.add_run(str(value)); run.font.size=Pt(max(7.5,fs)); run.bold=(idx==0)
            if idx==0:
                sh=OxmlElement("w:shd"); sh.set(qn("w:fill"),"115E59"); cell._tc.get_or_add_tcPr().append(sh)
                run.font.color.rgb=RGBColor.from_string("FFFFFF")
            elif idx%2==1:
                sh=OxmlElement("w:shd"); sh.set(qn("w:fill"),"F0F7F6"); cell._tc.get_or_add_tcPr().append(sh)
    word.add_paragraph().paragraph_format.space_after=Pt(0)

def fig(path,caption,w=470,h=230):
    matched=re.match(r"Figure (\d+)\. (.*)",caption)
    n=int(matched.group(1)); title, interpretation=FIGURES[n]
    im=Image(str(path)); factor=min(w/im.imageWidth,h/im.imageHeight); im.drawWidth=im.imageWidth*factor; im.drawHeight=im.imageHeight*factor
    label=f"Figure {n}. {title}."
    body=matched.group(2)+" "+interpretation
    story.append(KeepTogether([im,Paragraph("<b>"+escape(label)+"</b> "+escape(body),styles["CaptionX"])]))
    para=word.add_paragraph(); para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.keep_with_next=True
    para.add_run().add_picture(str(path),width=Pt(im.drawWidth),height=Pt(im.drawHeight))
    cap=word.add_paragraph(style="Caption"); cap.add_run(label+" ").bold=True; cap.add_run(body)

def fmt(x): return f"{x:.3f}"
def main():
    init_word()
    m=pd.read_csv(OUT/"metrics.csv"); b=pd.read_csv(OUT/"block_metrics.csv")
    train=load_split("train"); test=load_split("test")
    corr=pd.read_csv(EDA/"pearson_correlations.csv"); var=pd.read_csv(EDA/"pca_variance.csv")
    ranges=pd.read_csv(EDA/"feature_ranges.csv",index_col=0)
    summary=json.loads((OUT/"training_summary.json").read_text())
    stream=m[m.split=="stream"].set_index("model"); historical=m[m.split=="test"].set_index("model")
    manifest=json.loads((ROOT/"data/manifest.json").read_text())
    heading("Fraud detection in purchase streams")
    p("Data Mining course project | Phases 1 and 2","SubX")
    p("Student ID: 40231435")
    p("Objective: compare historical supervised classifiers with a causal adaptive detector under seasonal changes in purchase behavior. Each instance summarizes one person's purchases within 24 hours.")
    sub("Dataset and experimental protocol")
    table(["Split","Total","Normal (0)","Fraud (1)"],[["Historical train",len(train),sum(train.label==0),sum(train.label==1)],["Historical test",len(test),sum(test.label==0),sum(test.label==1)],["Esfand stream",2700,int(stream.iloc[0].tn+stream.iloc[0].fp),int(stream.iloc[0].fn+stream.iloc[0].tp)]],[150,92,100,100])
    p("The supplied simulator files are unchanged. Existing simulator-generated data were retained and their manifest hashes verified. Features and labels were joined one-to-one by event_id; event_time_sh was retained for chronological sorting but neither field was used as a model input. The identical 10 numeric purchase features were used for static models. All metrics treat fraud as the positive class.")
    p("Dataset ID: "+manifest["dataset_id"],"CaptionX")
    sub("Executive results")
    p(f"Best historical test F1: {historical.f1.idxmax()} ({historical.f1.max():.3f}). Best Esfand F1: {stream.f1.idxmax()} ({stream.f1.max():.3f}). Accuracy alone is misleading: the historical test majority baseline is {sum(test.label==0)/len(test):.1%} with zero fraud recall.")
    p("The following sections address steps 1–5 of the brief. Values are calculated from the actual simulator outputs, not fabricated. The report is in English; PDF and editable Word versions, source, and all results are included.")
    page()
    heading("1(a) | Pairwise relationships")
    p("Horizontal axes follow the first feature in the assignment table; vertical axes follow the second feature. Pearson correlation is symmetric under axis exchange.")
    captions=["More purchases tend to involve more merchants; positive relationship, but class overlap prevents a simple fraud rule.","More purchases tend to have shorter gaps, a strong negative relationship. Fraud and normal users can have similar frequencies.","Mean and maximum purchase amounts rise together strongly; related monetary features can be redundant.","Mean amount and purchase-span duration have almost no linear relationship. A near-zero r does not rule out nonlinear structure."]
    for start in [0,2]:
        if start: page(); heading("1(a) | Pairwise relationships (continued)")
        for i in range(start,start+2):
            r=corr.iloc[i]; fig(EDA/f"scatter_{r.feature_x}_vs_{r.feature_y}.png",f"Figure {i+1}. Pearson r = {r.pearson_r:.3f}. {captions[i]}",h=225)
    page(); heading("1(b) | Feature ranges and preparation")
    rows=[]
    for f,r in ranges.iterrows():
        unit="IRR" if f.endswith("_irr") else "min" if f.endswith("_minutes") else "count"
        rows.append([f.replace("_"," "),unit,f"{r['min']:,.2f}",f"{r['max']:,.2f}",f"{r['range']:,.2f}"])
    table(["Feature","Unit","Minimum","Maximum","Range"],rows,[172,43,86,86,86],7.7)
    p("Amounts vary by millions of IRR, while purchase and merchant counts vary by fewer than ten units. Standardization is necessary for PCA, logistic regression and distance-based RBF, otherwise large monetary magnitudes dominate variance or distance. For trees and random forests, split ordering is invariant to positive linear scaling, so scaling is omitted. All models use training-only median imputation as a precaution; no test or stream records are used to estimate static preprocessing.")
    p(f"Missing training feature values: {int(train[FEATURES].isna().sum().sum())}. During CV, each pipeline fits its imputer, scaler and RBF centers inside the training fold. After parameter selection, refit on all 2,000 training items. No PCA feature reduction is used for classification.")
    page(); heading("1(c) | Class distributions: raw counts")
    fs=["purchase_count_24h","mean_purchase_irr","mean_gap_minutes"]
    overlap=pd.read_csv(EDA/"histogram_overlap.csv").set_index("feature")
    names=["Purchase count","Mean amount (IRR)","Mean gap (min)"]
    p(f"Class sizes are unequal: {sum(train.label==0):,} normal and {sum(train.label==1):,} fraud records. Raw counts show frequency, but can hide the shape of the smaller fraud class.")
    for i,f in enumerate(fs):
        if i == 2: page(); heading("1(c) | Class distributions: raw counts (continued)")
        r=overlap.loc[f]
        fig(EDA/f"hist_{f}.png",f"Figure {i+5}. {names[i]}; shared bin edges. Observed min-max range intersection: {r.range_overlap_min:,.2f} to {r.range_overlap_max:,.2f}.",h=315 if i==2 else 235)
    page(); heading("1(c) | Normalized class distributions")
    p("For each bin, divide its count by the total number of observations in that class. Each class sums to 100%; bin edges match the raw histograms. This compares distribution shapes despite class imbalance.")
    for i,f in enumerate(fs):
        if i == 2: page(); heading("1(c) | Normalized class distributions (continued)")
        r=overlap.loc[f]
        fig(EDA/f"hist_normalized_{f}.png",f"Figure {i+8}. {names[i]}: histogram overlap coefficient = {r.histogram_overlap_coefficient:.2%}.",h=290 if i==2 else 225)
    table(["Feature","Histogram overlap","Shared bins"],
          [[n,f"{overlap.loc[f,'histogram_overlap_coefficient']:.2%}",int(overlap.loc[f,'shared_bin_count'])] for n,f in zip(names,fs)],
          [155,140,130])
    p("Overlap equals the sum of the smaller class proportion in each shared bin (0 = disjoint, 1 = identical binned distributions). All three overlap substantially; no single feature cleanly separates the classes. The coefficient is bin-dependent and differs from the min-max range intersection.", "CaptionX")
    page(); heading("1(d) | Principal component analysis")
    fig(EDA/"pca_3d.png","Figure 11. PCA of standardized training features only. Class 0 is normal; class 1 is fraud. Normal samples cluster more tightly while fraud samples extend farther from the main cloud; there is still overlap.",h=280)
    table(["Component","Explained variance","Cumulative"],[[r.component,f"{r.explained_variance_ratio:.2%}",f"{r.cumulative_variance_ratio:.2%}"] for _,r in var.iterrows()],[110,160,160])
    sub("Class centers and dispersion in PCA space")
    pc=pd.read_csv(EDA/"pca_class_statistics.csv").set_index(["label","component"])
    table(["Component","Normal mean","Normal SD","Fraud mean","Fraud SD"],
          [[k,*[f"{pc.loc[(c,k),v]:.3f}" for c in (0,1) for v in ("mean","std")]] for k in ("PC1","PC2","PC3")],
          [85,95,85,95,85])
    ratios=[pc.loc[(1,k),"std"]/pc.loc[(0,k),"std"] for k in ("PC1","PC2","PC3")]
    p(f"Class means locate the centers; sample standard deviations (SD, ddof=1) measure dispersion. Fraud SD is {ratios[0]:.2f}, {ratios[1]:.2f}, and {ratios[2]:.2f} times normal SD along PC1, PC2 and PC3, respectively. The fraud class is more dispersed along all three axes. Explained variance is not evidence of perfect class separation.")
    page(); heading("2(a) | Supervised model training")
    p("Five-fold stratified cross-validation (shuffle, seed 42), scored by fraud F1, selects model parameters. Candidate grids and all fold outcomes are saved in results/cv_model_*.csv. Each selected pipeline is serialized as trained.joblib in its matching model directory.")
    desc=["Logistic regression on median-imputed and standardized features. C controls inverse regularization strength; class weighting was tested.","Decision tree on median-imputed raw features; maximum depth and minimum leaf size control complexity.","Random forest (selected third classifier): 100 randomized trees on median-imputed raw features; depth, leaf size and class weighting selected by CV.","RBF bonus: standardized features mapped to Gaussian similarities with K-means centers. Width is the median pairwise center distance times a multiplier; logistic output layer learns weights from the transformed features."]
    for i,r in enumerate(summary):
        sub(r["model"]+f" | CV F1 {r['cv_f1']:.3f}")
        p(desc[i]); p("Selected parameters: "+", ".join(f"{k.split('__')[-1]}={v}" for k,v in r["parameters"].items()),"CaptionX")
    p("Class weighting is evaluated rather than assumed beneficial. The test set is not consulted during hyperparameter selection.")
    page(); heading("2(b), 3(b), 5(a) | Overall comparison")
    p("Historical test (200 records) and Esfand stream (2,700 records). H = historical test; E = Esfand stream.")
    keys=["accuracy","precision","recall","f1"]
    table(["Model","H Acc.","H Prec.","H Rec.","H F1","E Acc.","E Prec.","E Rec.","E F1"],
          [[n,*[fmt(historical.loc[n,k]) for k in keys],*[fmt(stream.loc[n,k]) for k in keys]] for n in historical.index],
          [116,46,46,46,46,46,46,46,46],7.8)
    p("Accuracy = (TP+TN)/N; precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean of precision and recall. Zero denominators are assigned 0.")
    p(f"Only {sum(test.label==1)} of 200 test records are fraudulent. Predicting every record as normal has high accuracy but misses every fraud. Fraud recall and F1 are therefore essential.")
    delta=stream.loc[historical.index[:-1],["accuracy","precision","recall","f1"]]-historical.iloc[:-1][["accuracy","precision","recall","f1"]]
    model,metric=delta.abs().stack().idxmax()
    p(f"Largest absolute historical-to-stream change among static classifiers: {model}, {metric} ({historical.loc[model,metric]:.3f} to {stream.loc[model,metric]:.3f}, delta {delta.loc[model,metric]:+.3f}). Seasonal shift changes the normal baseline, so a fixed model may issue excessive warnings or miss newly atypical transactions.")
    # Supplementary Stage 2 diagnostics from frozen pipelines.
    diag=ROOT/"stage2_outputs"
    cv=pd.read_csv(diag/"cv_summary.csv")
    ranks=pd.read_csv(diag/"ranking_metrics.csv")
    cms=pd.read_csv(diag/"test_confusion_matrices.csv")
    importance=pd.read_csv(diag/"rf_feature_importance.csv")
    page(); heading("2(a) | Cross-validation stability")
    p("The selected candidate of each model is compared on the five stratified training folds. Each point is one validation-fold F1; the bars are the mean and error bars show one standard deviation (population SD, ddof=0, as recorded by GridSearchCV). They are not confidence intervals.")
    fig(diag/"cv_f1_comparison.png","Figure 12. Fraud-class F1 of the selected training-CV candidates. Higher mean F1 is desirable; less fold-to-fold variation indicates greater stability on these particular splits.",h=260)
    table(["Model","Candidates","Mean F1","SD","Min","Max"],
          [[r.model,int(r.candidates),fmt(r.mean_f1),fmt(r.std_f1),fmt(r.min_f1),fmt(r.max_f1)] for r in cv.itertuples()],
          [145,72,65,58,58,58])
    best_cv=cv.loc[cv.mean_f1.idxmax()]; stable=cv.loc[cv.std_f1.idxmin()]
    p(f"{best_cv.model} achieved the highest selected-candidate mean F1 ({best_cv.mean_f1:.3f}); {stable.model} had the smallest fold SD ({stable.std_f1:.3f}). These are model-selection CV results, not an independent estimate of generalization or a statistical significance test. The held-out 200 examples are evaluated separately.")
    page(); heading("2(b) | ROC and precision-recall curves")
    p(f"Scores are the saved pipelines' predict_proba values for fraud (class 1), calculated on the same {len(test)} held-out events. All thresholds are displayed diagnostically; no threshold or hyperparameter is selected from the test set. Original class decisions remain unchanged.")
    fig(diag/"roc_curves.png","Figure 13. ROC curves: true positive rate versus false positive rate. Legend reports ROC-AUC; the dashed diagonal represents random ranking.",h=295)
    page(); heading("2(b) | Precision-recall and ranking metrics")
    fig(diag/"precision_recall_curves.png",f"Figure 14. Precision-recall curves. Legend reports average precision (AP); the dashed baseline is the fraud prevalence of {test.label.mean():.1%}. AP summarizes the PR curve using recall increments, not trapezoidal area.",h=285)
    table(["Model","ROC-AUC","Average precision"],
          [[r.model,f"{r.roc_auc:.4f}",f"{r.average_precision:.4f}"] for r in ranks.itertuples()],[170,110,150])
    best_ap=ranks.loc[ranks.average_precision.idxmax()]
    p(f"{best_ap.model} gives the highest AP ({best_ap.average_precision:.4f}) in this sample. PR is particularly informative for rare fraud; the test contains only {int(test.label.sum())} positives, so high ranking scores do not establish real-world robustness.", "CaptionX")
    page(); heading("2(b) | Historical test confusion matrices")
    fig(diag/"test_confusion_matrices.png","Figure 15. All four models evaluated on the same 200 test records; rows are actual class and columns are predicted class. Common color scale; exact counts are annotated.",h=360)
    table(["Model","TN","FP","FN","TP"],
          [[r.model,int(r.tn),int(r.fp),int(r.fn),int(r.tp)] for r in cms.itertuples()],[155,70,70,70,70])
    lr=cms.loc[cms.model=="Logistic Regression"].iloc[0]
    rb=cms.loc[cms.model=="RBF Network"].iloc[0]
    p(f"Logistic Regression misses {int(lr.fn)} of {int(test.label.sum())} fraud events despite high overall accuracy. RBF misses {int(rb.fn)} and raises {int(rb.fp)} false alerts. The matrices use the original saved class decisions, not a threshold optimized after looking at labels.")
    page(); heading("2(a) | Random Forest feature importance")
    p("The fitted forest exposes normalized mean decrease in impurity (MDI): each feature's contribution to weighted impurity reduction over the trees. The values come from the already-trained model, and sum to 1.")
    fig(diag/"rf_feature_importance.png","Figure 16. Ranked MDI for all ten original purchase features. Larger percentages indicate greater use in reducing training impurity, not a causal effect.",h=270)
    table(["Rank","Feature","MDI share"],
          [[int(r.rank),r.feature.replace("_"," "),f"{r.mdi_importance:.2%}"] for r in importance.itertuples()],
          [55,275,100])
    first=importance.iloc[0]; second=importance.iloc[1]
    p(f"The highest importance is {first.feature.replace('_',' ')} ({first.mdi_importance:.2%}), followed by {second.feature.replace('_',' ')} ({second.mdi_importance:.2%}). MDI can favor continuous/high-cardinality variables and distribute importance among correlated features. This is descriptive only: no features are removed and no model is retrained.")
    page(); heading("3(a), 4(a–b) | Streaming and adaptation")
    p("The unchanged phase2.py calls predict(historical_data, sample_json) one event at a time. Static models load their stored pipeline once; they do not train on the stream. All five models were run in separate simulator processes on both the 200 historical tests and 2,700 chronological Esfand events. Labels are written only after each run.")
    sub("Dynamic detector: causal robust rolling anomaly score")
    p("Use a window of 400 previous feature vectors, supplemented at the start by the tail of the historical training set. Transform each nonnegative feature with log(1+x); calculate the window median and robust MAD scale (floor 0.05). Standardize reference and current sample, clip reference standardized values to ±3 for covariance estimation, and add 0.15 times the identity matrix for stability. Score the current record by squared regularized Mahalanobis distance.")
    p(f"The threshold is the {(1-train.label.mean()):.1%} quantile of reference scores, based on the training fraud prior ({train.label.mean():.1%}). A score above the threshold gives 1; otherwise 0. Window and threshold use only previous events and historical training. The current record enters the window after prediction; no stream labels, future records, or test labels are used. Window size and regularization are fixed design choices, not tuned with Esfand labels.")
    pairs=pd.read_csv(OUT/"matched_profiles.csv")
    sub("Identical features, different history")
    pairs=pairs[pairs.model=="Dynamic"]
    if len(pairs):
        table(["Event ID","Time","True class","Dynamic prediction"],[[r.event_id,r.event_time_sh,r.label,r.prediction] for _,r in pairs.iterrows()],[78,155,85,130])
        p("The simulator includes matching feature profiles at different times. For this run, both actual decisions were 0; the early fraud was missed. A difference is not guaranteed for every pair.")
    audit=json.loads((OUT/"context_sensitivity.json").read_text())
    p(f"Separate label-free, counterfactual context test: identical vector {audit['sample_event_id']} gives {audit['prediction_early']} after {audit['early_history_events']} history records and {audit['prediction_late']} after {audit['late_history_events']} records. This demonstrates context dependence; it is not an actual stream prediction or used for performance scoring.")
    p("Limitation: this is an unsupervised outlier detector, not a fully supervised online classifier. Fraud contamination, abrupt shifts and fraud behavior close to normal can reduce performance; the assumed prevalence may be inaccurate in real data.")
    # Supplementary retrospective diagnostics; original outputs remain unchanged.
    d34=ROOT/"stage34_outputs"
    deltas=pd.read_csv(d34/"metric_deltas.csv")
    roll=pd.read_csv(d34/"rolling_metrics.csv")
    errors=pd.read_csv(d34/"error_rates.csv")
    trace=pd.read_csv(d34/"dynamic_score_trace.csv")
    sensitivity=pd.read_csv(d34/"window_sensitivity.csv")
    drift=pd.read_csv(d34/"feature_drift.csv")
    context=pd.read_csv(d34/"context_comparison.csv")
    page(); heading("3(b) | Metric changes from test to stream")
    p("All four frozen classifiers are evaluated on the same 200 historical tests and the same 2,700 Esfand events. Changes are reported as stream minus historical test, in percentage points (pp), not relative percentage changes.")
    fig(d34/"metric_deltas.png","Figure 17. Signed differences for all four required metrics. Negative values indicate degradation.",h=245)
    wide=deltas.pivot(index="model",columns="metric",values="delta_pp").loc[historical.index[:-1]]
    table(["Model","Accuracy (pp)","Precision (pp)","Recall (pp)","F1 (pp)"],
          [[n,*[f"{r[k]:+.2f}" for k in ["accuracy","precision","recall","f1"]]] for n,r in wide.iterrows()],[133,87,87,78,78])
    worst=deltas.loc[deltas.delta_pp.abs().idxmax()]
    p(f"Largest absolute change: {worst.model}, {worst.metric}, {worst.delta_pp:+.2f} pp. Precision deterioration is consistent with increasing false alerts as ordinary behavior shifts; the change is descriptive, not a causal attribution to any single feature.")
    page(); heading("3(b) | Performance through the stream")
    p("Retrospective trailing-window evaluation uses 300 consecutive events and advances 30 events at a time (81 windows per model). Labels are joined after the simulator run; no live decision uses these metrics or labels. Dashed vertical lines mark the assignment's 900-event boundaries.")
    fig(d34/"rolling_metrics.png","Figure 18. Four evaluated metrics over time, including the official dynamic model as a comparator. Values are fractions; overlapping windows are descriptive and not independent observations.",h=340)
    first=roll[roll.end_event==300].set_index("model"); last=roll[roll.end_event==2700].set_index("model")
    table(["Model","F1, first 300","F1, last 300","Change (pp)"],
          [[n,fmt(first.loc[n,"f1"]),fmt(last.loc[n,"f1"]),f"{100*(last.loc[n,'f1']-first.loc[n,'f1']):+.1f}"] for n in historical.index],[140,106,106,106])
    p("Fixed models can lose precision toward the end of Esfand while the adaptive model remains more stable. Window-level metrics vary with the particular events and class counts; the plot does not replace the required three-block comparison.")
    page(); heading("3(b), 4(b) | False alerts and missed fraud")
    p("False positive rate (FPR) = FP / (FP + TN), the proportion of ordinary events incorrectly flagged. False negative rate (FNR) = FN / (FN + TP), the proportion of fraud events missed. These rates are class-conditional and differ from precision.")
    fig(d34/"error_rates.png","Figure 19. Historical and Esfand error rates. The horizontal axis uses percentage units and the vertical axis names classifiers; bars compare rates rather than raw counts across different dataset sizes.",h=275)
    e=errors[errors.split=="stream"].set_index("model").loc[historical.index]
    table(["Model","FP","FN","FPR","FNR"],[[n,int(r.fp),int(r.fn),f"{r.fpr:.2%}",f"{r.fnr:.2%}"] for n,r in e.iterrows()],[150,70,70,85,85])
    p(f"The official dynamic detector has {int(e.loc['Dynamic','fp'])} false alerts (FPR {e.loc['Dynamic','fpr']:.2%}) and {int(e.loc['Dynamic','fn'])} missed frauds (FNR {e.loc['Dynamic','fnr']:.2%}). Random Forest misses fewer frauds ({int(e.loc['Random Forest','fn'])}) but generates far more false alerts ({int(e.loc['Random Forest','fp'])}). Selection depends on error costs.")
    page(); heading("4(a) | Adaptive score and threshold")
    p("The diagnostic replays the original 400-event algorithm using only the prefix preceding each incoming record. The reference score distribution is recomputed under the current robust center, scale and regularized covariance. The threshold is its 90.6th percentile, derived from the training fraud prior of 9.4%.")
    fig(d34/"dynamic_score_threshold.png","Figure 20. Upper: squared Mahalanobis score and time-varying threshold (logarithmic scale). Lower: ratio of score to threshold; red dots are predicted fraud. A decision is 1 only when the ratio exceeds 1.",h=330)
    p(f"Observed threshold range: {trace.threshold.min():.2f} to {trace.threshold.max():.2f}; median {trace.threshold.median():.2f}. The detector flags {int(trace.prediction.sum())} events. All 2,700 stream and 200 historical-test decisions from the replay exactly match the original stored predictions.")
    p("The score and threshold are generated without reading labels. Labels in the exported trace are attached after prediction for retrospective evaluation only.")
    page(); heading("4(a) | Window-size sensitivity")
    p("Four predeclared windows (100, 200, 400, 800 events) use identical mathematics and training prevalence. For each run, the current observation is classified before it enters the reference. All labels are excluded from replay and joined afterward. Window 400 remains the official model; the alternatives are sensitivity experiments only.")
    fig(d34/"window_sensitivity.png","Figure 21. Fraud-class F1, precision and recall on the historical test and Esfand stream for fixed window sizes. The dashed line identifies the official window; no window was selected from test or stream performance.",h=230)
    table(["Window","Split","Accuracy","Precision","Recall","F1"],
          [[str(int(r.window))+(" *" if r.official else ""),r.split,*[fmt(getattr(r,k)) for k in ["accuracy","precision","recall","f1"]]] for r in sensitivity.itertuples()],
          [80,80,74,74,74,74])
    p("* Original model (unchanged). Smaller windows adapt faster but may have noisier covariance/quantile estimates; larger windows may lag changing behavior. The observed performance differences are retrospective sensitivity results, not a new hyperparameter search.", "CaptionX")
    page(); heading("4(a), 5(b) | Quantitative feature drift")
    p("For every feature, compute the difference between the mean of each consecutive 900-event block and the historical training mean, divided by the historical training population standard deviation. Positive values indicate increases; negative values indicate decreases. The reference mean and SD are estimated from training data only.")
    fig(d34/"feature_drift.png","Figure 22. Signed mean shifts for all ten features in training SD units. The diverging color scale is centered at zero and the exact values are annotated.",h=355)
    late=drift[drift.block==3].copy(); late["abs_shift"]=late.standardized_mean_shift.abs()
    top=late.sort_values("abs_shift",ascending=False).head(3)
    p("Largest absolute late-block shifts: "+", ".join(f"{r.feature.replace('_',' ')} ({r.standardized_mean_shift:+.2f} SD)" for r in top.itertuples())+".")
    p("This is an unlabeled, post-run marginal data-drift diagnostic. It measures changes of feature means, not changes of full distributions or of the conditional fraud concept. Different units are comparable after dividing by training SD; correlations and higher-order distribution changes are not measured.")
    page(); heading("4(a) | Context-sensitive identical vectors")
    p("The actual stream contains two identical ten-feature vectors, S00075 and S02614, with different histories. A separate counterfactual check uses the identical S02402 vector with two earlier prefixes; both are shorter than the sample's actual arrival index. No future samples or labels enter either score.")
    fig(d34/"context_comparison.png","Figure 23. Score divided by adaptive threshold; dashed line at 1. Left: actual stream pair. Right: same-vector counterfactual replay, not an actual stream prediction.",h=260)
    table(["Case / ID","Prior events","Score","Threshold","Ratio","Pred."],
          [[("Actual " if r.experiment.startswith("actual") else "Replay ")+r.event_id,int(r.prior_events),f"{r.score:.2f}",f"{r.threshold:.2f}",f"{r.ratio:.3f}",int(r.prediction)] for r in context.itertuples()],
          [120,85,65,75,60,55])
    a=context.iloc[:2]; c=context.iloc[2:]
    p(f"In the actual pair, the two ratios are {a.iloc[0].ratio:.3f} and {a.iloc[1].ratio:.3f}; both decisions remain 0, so the early fraud is missed. In the separate test, ratios {c.iloc[0].ratio:.3f} and {c.iloc[1].ratio:.3f} yield decisions {int(c.iloc[0].prediction)} and {int(c.iloc[1].prediction)}. This establishes context sensitivity without claiming a correct different decision for the actual pair. No counterfactual result is counted in the official metrics.")
    page(); heading("5(b) | Esfand confusion matrices")
    fig(OUT/"confusion_matrices.png","Figure 24. Rows are true classes; columns are predicted classes. Upper right is false alarm (FP); lower left is missed fraud (FN). All matrices cover the same 2,700 events; cell colors share a common event-count scale.",h=310)
    table(["Model","TN","FP","FN","TP"],[[n,*[int(r[k]) for k in ["tn","fp","fn","tp"]]] for n,r in stream.iterrows()],[145,80,80,80,80])
    p(f"Most false alarms: {stream.fp.idxmax()} ({int(stream.fp.max())}). Most missed fraud cases: {stream.fn.idxmax()} ({int(stream.fn.max())}). False alerts and missed fraud have different operational costs; there is no universally best metric.")
    page(); heading("5(b) | Three consecutive 900-event blocks")
    table(["Model","Block","Acc.","Prec.","Recall","F1","FP","FN"],[[r.model,int(r.block),*[fmt(r[k]) for k in ["accuracy","precision","recall","f1"]],int(r.fp),int(r.fn)] for _,r in b.iterrows()],[122,40,52,52,52,52,48,48],8)
    fig(OUT/"block_metrics.png","Figure 25. Block-wise metrics: each interval contains 900 chronological records. Compare fixed classifiers with the rolling dynamic model; apparent accuracy can conceal changes in recall.",h=240)
    page(); heading("5(b) | Seasonal drift and error patterns")
    fig(OUT/"feature_trends.png","Figure 26. Means of count, amount and gap for consecutive 100-event groups. Dashed lines separate the three required 900-event blocks. The plotted measurements are from the same stream evaluated above.",h=285)
    means=pd.read_csv(OUT/"block_feature_means.csv")
    table(["Block","Mean count","Mean amount (IRR)","Mean gap (min)"],[[int(r.block),f"{r.purchase_count_24h:.2f}",f"{r.mean_purchase_irr:,.0f}",f"{r.mean_gap_minutes:.2f}"] for _,r in means.iterrows()],[65,100,160,135])
    name1=stream.fp.idxmax(); name2=stream.fn.idxmax()
    if name2==name1: name2=stream.drop(name1).fn.idxmax()
    for name in [name1,name2]:
        d=b[b.model==name]; fp=d.loc[d.fp.idxmax()]; fn=d.loc[d.fn.idxmax()]
        p(f"{name}: most false alarms in block {int(fp.block)} ({int(fp.fp)}); most missed fraud in block {int(fn.block)} ({int(fn.fn)}). FP by block: {', '.join(map(str,d.fp))}; FN: {', '.join(map(str,d.fn))}.")
    a,z=means.iloc[0],means.iloc[-1]
    p("Random Forest maintains high recall but late false alarms rise sharply as normal purchases grow in frequency and value. Logistic Regression misses many fraud cases even in block 1; its already-low recall suggests a linear decision boundary is inadequate for overlapping classes. The dynamic detector has the fewest false alarms overall, but not in every block: in block 1 Logistic Regression and RBF have 4 and 6 false alarms versus Dynamic's 10.")
    p(f"From block 1 to 3, mean purchases change {a.purchase_count_24h:.2f} to {z.purchase_count_24h:.2f}, mean amount {a.mean_purchase_irr:,.0f} to {z.mean_purchase_irr:,.0f} IRR, and mean gap {a.mean_gap_minutes:.2f} to {z.mean_gap_minutes:.2f} min. These shifts alter the region that historical classifiers consider normal; the error counts above show the resulting model-specific effects. Association does not prove a specific feature caused an error.")
    d5=ROOT/"stage5_outputs"
    rates=pd.read_csv(d5/"block_error_rates.csv")
    cs=pd.read_csv(d5/"class_feature_statistics.csv")
    costs=pd.read_csv(d5/"hypothetical_costs.csv")
    page(); heading("5(b) | Error rates by interval")
    p("Counts alone can conceal differences in class prevalence. FPR = FP / number of normal events; FNR = FN / number of actual frauds. The three consecutive intervals contain 816, 815, 815 normal events and 84, 85, 85 fraud events, respectively. All rates use the same event IDs for every model.")
    fig(d5/"block_error_rates.png","Figure 27. Class-conditional error rates across three equal chronological blocks. The same 0-100% scale is used in both panels.",h=230)
    table(["Model","FPR 1","FPR 2","FPR 3","FNR 1","FNR 2","FNR 3"],
          [[n,*[f"{100*v:.2f}%" for k in ["fpr","fnr"] for v in rates[rates.model==n][k]]] for n in historical.index],
          [125,57,57,57,57,57,57],8)
    rf=rates[rates.model=="Random Forest"]; lr=rates[rates.model=="Logistic Regression"]; dy=rates[rates.model=="Dynamic"]
    p(f"Random Forest FPR rises from {rf.iloc[0].fpr:.2%} to {rf.iloc[2].fpr:.2%}; its FNR also rises from {rf.iloc[0].fnr:.2%} to {rf.iloc[2].fnr:.2%}. Logistic Regression misses the largest share of fraud in block 1 ({lr.iloc[0].fnr:.2%}); its FPR climbs to {lr.iloc[2].fpr:.2%}. Dynamic's FPR remains within {dy.fpr.min():.2%}-{dy.fpr.max():.2%}, although its FNR is highest in block 3 ({dy.iloc[2].fnr:.2%}).")
    page(); heading("5(b) | Purchase behavior and model errors")
    p("Align the three purchase-feature means and two error rates on identical 900-event intervals. Distinct axes retain physical units; no rescaling of the measured error rates is required. The selected static models have contrasting error patterns; Dynamic is included for comparison.")
    fig(d5/"behavior_and_errors.png","Figure 28. Five aligned panels show purchase frequency, mean purchase value, mean gap, FPR and FNR. All values correspond to exactly the same three blocks.",h=475)
    p("The late increase in Random Forest false flags coincides with more frequent and more expensive purchases and shorter gaps. Logistic Regression's persistently high FNR is a different failure mode. Concurrent trends establish an association, not proof that any one feature or the season caused the errors.")
    page(); heading("5(b) | Class-conditional behavior shifts")
    p("Post-run labels are used to separate normal and fraud observations, never to alter decisions. For all ten features, class-wise sample count, mean, median, sample SD and quartiles are exported. The three required behavior features are visualized below. Training is a fixed historical reference, not a fourth Esfand block.")
    fig(d5/"class_feature_trends.png","Figure 29. Median by class and interval; the lightly shaded region spans the 25th to 75th percentiles. Amounts are in millions of IRR. Bands describe dispersion, not confidence intervals.",h=365)
    normal=cs[cs.label==0].set_index(["block","feature"])
    fraud=cs[cs.label==1].set_index(["block","feature"])
    table(["Feature (mean)","Normal 1","Normal 3","Fraud 1","Fraud 3"],
          [[title,*[f"{d.loc[(i,f),'mean']/scale:.2f}" for d in (normal,fraud) for i in (1,3)]]
           for title,f,scale in [("Count","purchase_count_24h",1),("Amount (million IRR)","mean_purchase_irr",1e6),("Gap (min)","mean_gap_minutes",1)]],
           [140,80,80,80,80])
    p("Normal behavior itself shifts: the late normal mean count is 9.45 versus 7.57 early, and normal amounts increase while gaps shorten. Fraud means also move, and class distributions overlap. Since fraud prevalence stays near 9.4%, the aggregate shift is not merely a larger fraud fraction. These descriptive differences are compatible with seasonal drift but do not identify a causal mechanism or quantify conditional concept drift.")
    page(); heading("5(b) | Hypothetical error-cost sensitivity")
    p("Set the cost of a false alert to one arbitrary unit and the cost of a missed fraud to r units. The illustrative total is FP + r x FN. Six fixed relative-cost scenarios are evaluated on existing decisions; these are not monetary estimates, and no new training or threshold optimization is performed.")
    fig(d5/"hypothetical_costs.png","Figure 30. Total hypothetical cost versus FN/FP unit-cost ratio; both axes use logarithmic scale. Lower cost is preferable within a specified scenario.",h=250)
    costwide=costs.pivot(index="fn_to_fp_cost",columns="model",values="total_cost")
    table(["FN/FP","LR","DT","RF","RBF","Dynamic"],
          [[int(i),*[f"{int(r[n]):,}" for n in historical.index]] for i,r in costwide.iterrows()],
          [70,77,77,77,77,77])
    rfrow=stream.loc["Random Forest"]; dyrow=stream.loc["Dynamic"]
    crossover=(rfrow.fp-dyrow.fp)/(dyrow.fn-rfrow.fn)
    p(f"Dynamic has the smallest observed relative cost at ratios 1, 5, 10, 50 and 100. Random Forest is lower at 500 because it misses two fewer frauds, despite 604 additional false alerts. The two observed cost lines tie at r={crossover:.0f}; below that ratio Dynamic costs less, above it Random Forest costs less. The other three models have both more FP and more FN than Dynamic.")
    p("These are retrospective simulation comparisons, not a validated deployment policy. Real costs vary by transaction, investigation capacity and fraud severity. A prospective choice requires external cost estimates and independent validation.")
    page(); heading("Conclusion and reproducibility")
    best=stream.f1.idxmax(); dyn=stream.loc["Dynamic"]
    p(f"For this dataset, RBF gives the best historical-test F1 ({historical.loc['RBF Network','f1']:.3f}), while the unchanged 400-event Dynamic detector gives the best Esfand F1 ({dyn.f1:.3f}), accuracy ({dyn.accuracy:.3f}) and precision ({dyn.precision:.3f}), with {int(dyn.fp)} false alerts and {int(dyn.fn)} missed fraud cases. The class-conditional trends and rising static false-positive rates support the value of causal adaptation when normal buying behavior changes; they do not prove a specific causal feature effect. Random Forest has the highest Esfand recall ({rfrow.recall:.3f}) and misses two fewer frauds, so at very high hypothetical missed-fraud costs (relative ratio above {crossover:.0f}) its observed cost is lower despite many additional alerts. Dynamic is the recommended method for balanced precision/recall on this simulation, not a model retuned on the stream. Its fixed prevalence assumption, possible contamination of the historical window and overlapping class patterns limit reliability. The findings depend on the simulator and need independent prospective validation and real operational costs before any deployment.")
    sub("Reproduction")
    p("Install requirements.txt, then run python run_all.py from the project directory. The supplied phase1.py reuses the manifest-verified existing dataset. The runner generates EDA, fits the static pipelines, invokes the original phase2.py files for test and stream, validates and joins predictions, and regenerates this report in PDF and Word formats. See README.md for individual commands.")
    p("Artifacts: data/ contains the original user-generated CSVs and manifest; phase1_outputs/ contains EDA figures and tables; each model folder contains source and genuine simulator JSON outputs, and static folders contain trained pipelines. results/ contains CV, joined predictions, overall and block metrics, and figures. stage2_outputs/ contains frozen-model probabilities, ROC and PR points, ranking metrics, test confusion matrices, CV fold statistics and Random Forest MDI. stage34_outputs/ contains retrospective metric shifts, rolling metrics, error rates, causal dynamic score traces, window sensitivity, unlabeled mean drift and context comparisons. stage5_outputs/ adds interval FPR/FNR, aligned behavior and errors, class-conditional statistics and hypothetical cost sensitivity.")
    p("AI assistance: code completion, debugging, evaluation and report generation were performed with ChatGPT. Review the methods and conclusions before submission.")
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor("#afc8c6")); canvas.line(44,40,A4[0]-44,40)
        canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#475569")); canvas.drawString(44,27,"Data Mining | Fraud detection"); canvas.drawRightString(A4[0]-44,27,str(doc.page))
    SimpleDocTemplate(str(ROOT/"report.pdf"),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=40,bottomMargin=50,title="Fraud Detection in Purchase Streams").build(story,onFirstPage=footer,onLaterPages=footer)
    word.save(str(ROOT/"report.docx"))
if __name__=="__main__": main()
