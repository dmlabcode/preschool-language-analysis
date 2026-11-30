# Automated Measurement of Child and Teacher Language in Preschool Classrooms

**User Guide & Data Dictionary**

## Contents

- **Automated Measurement of Child and Teacher Language.R**: R script used for statistical modeling.
- **auto.meas.child.teach.csv**: Primary longitudinal dataset containing automated language measures and standardized assessment scores.

## Dataset Overview & Processing Pipeline

This dataset contains repeated naturalistic observations of children across three annual preschool classroom cohorts. Participating classrooms served children with hearing loss (HL) and typically hearing (TH) peers.

- **Audio Recording:** During classroom observation sessions, participating children wore vests equipped with personal audio recorders.
- **Diarization & Transcription:** Audio recordings from each child’s recorder were processed using VTC 1.0 to classify speech segments as key child (KCHI), other child (CHI), female adult (FEM), or male adult (MAL). Speech segments were transcribed and segmented into utterances using Whisper large-v2. All participating classrooms were led by female teachers, so the analysis uses KCHI and FEM metrics to examine each child’s language and the teacher speech captured on that child’s recorder.
- **Language Metrics:** Mean Length of Utterance (**MLU**) was computed separately for the key child and the teacher for each observation session.
- **Standardized Assessments:** Children’s receptive and expressive language abilities were evaluated at two time points using the Preschool Language Scales, Fifth Edition (**PLS-5**): fall (pre-test) and spring (post-test).

### Data Structure & Missing Values

- **Row Structure:** The dataset contains 653 child-observation records from 44 children. Each row represents one unique child within one cohort on a single observation date and is uniquely identified by the combination of `Subject_ID` and `obs_id`.
- **Participant Identifiers:** Public subject identifiers are study codes. The research team retains a separate, private mapping file linking these codes to the children’s actual identifiers.
- **Observation-Level vs. Child-Level Variables:** Language output metrics (mluKCHI, mluFEM) and timing of observation variables (timeInStudyMonths, semester) vary across rows within a subject. Demographic variables (hearingStatus, cohort) and test scores (any variables beginning with AC\_ or EC\_, timeBetweenPLSMonths) are child-level variables and repeat across all observation rows for a given child.
- **Missing Data:** Missing values are coded as `NA`. Assessment scores are missing when the assessment was not administered, and the interval between assessments is missing when either administration is unavailable.

## Data Dictionary (auto.meas.child.teach.csv)

| Variable | Description |
|:-------------------|:---------------------------------------------------|
| Subject_ID | Unique study code for each participating child, linked to the child’s actual identifier through a separate, private mapping file |
| hearingStatus | Child’s hearing status classification, where HL = hearing loss and TH = typically hearing |
| cohort | Study cohort in which the child was enrolled, coded as 1, 2, and 3 for the first, second, and third study cohorts, respectively. Calendar years are intentionally omitted. |
| semester | Academic semester of the observation, defined as fall (August–December) and spring (January–May) |
| obs_id | Unique identifier for a specific classroom observation session/date |
| timeInStudyMonths | Elapsed time in months between the cohort's first observation date and the current observation date |
| mluKCHI | Child MLU, defined as total words divided by total utterances produced by the recorder-wearing child during the observation session |
| mluFEM | Teacher MLU, defined as total words divided by total utterances classified as teacher speech captured on the child's recorder during the observation session |
| AC_Raw_Pre | Child’s PLS-5 Auditory Comprehension (AC) raw score at fall pre-test |
| AC_Standard_Pre | Child’s PLS-5 AC age-normed standard score at fall pre-test |
| EC_Raw_Pre | Child’s PLS-5 Expressive Communication (EC) raw score at fall pre-test |
| EC_Standard_Pre | Child’s PLS-5 EC age-normed standard score at fall pre-test |
| AC_Raw_Post | Child’s PLS-5 AC raw score at spring post-test |
| AC_Standard_Post | Child’s PLS-5 AC age-normed standard score at spring post-test |
| EC_Raw_Post | Child’s PLS-5 EC raw score at spring post-test |
| EC_Standard_Post | Child’s PLS-5 EC age-normed standard score at spring post-test |
| timeBetweenPLSMonths | Elapsed time in months between the pre-test and post-test PLS-5 administrations |
