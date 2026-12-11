# Listening beyond the star rating

An independent CIS617 project on public reviews of **University Health Truman Medical Center** in Kansas City, Missouri. The project asks what a patient experience team can learn from written feedback that it cannot see in a star rating alone.

[Open the consolidated notebook](truman_review_analysis.ipynb)

## Business introduction

University Health Truman Medical Center is an academic medical center in the UMKC Health Sciences District. Its services include emergency and trauma care, maternity care, surgery, imaging and specialty care. An online review might refer to one encounter or to several parts of a visit, so results here should not be treated as a scorecard for a particular department. See the [hospital’s official location and service directory](https://www.universityhealthkc.org/locations/university-health-truman-medical-center/).

## Dataset

| Dataset | Size | What it was used for |
|---|---:|---|
| Early Google Maps pilot | 5 | Descriptive statistics, word counts and manual review of named entities |
| Expanded hospital export | 200 | Distribution of 1–5 star ratings |
| Written reviews in the expanded export | 148 | Sentiment versus stars, topic modeling and review retrieval |
| Ratings without written text | 52 | Included in rating totals only |
| Long-review summary sample | 20 | The 10 longest five-star and 10 longest one-star reviews |

The expanded export contains review dates from February 2024 through November 2026. The analysis uses star ratings and comments, with VADER scores added for text analysis. The public package excludes the raw exports, profile identifiers, review links and verbatim patient accounts. Reviews are self-selected reports and do not establish clinical outcomes or verified service times.

## Executive summary

### Unit 2: Collection, descriptive statistics and word frequency

The early Google Maps pilot had four one-star ratings and one five-star rating. Its bag-of-words exercise lowercased text, removed punctuation and common words, and counted the remaining terms. In the expanded export, the ratings were concentrated at the extremes: **82 one-star and 92 five-star ratings**. A manager can use the distribution to see that feedback is polarized, and use word counts to decide what to read first. Word counts alone miss context: the word “wait” does not tell us whether a reviewer praised prompt care or reported a delay.

![Rating distribution for the expanded export](figures/ratings.png)

### Unit 3: Named entity recognition

I used spaCy to identify entities in the pilot and checked the labels in context. After correction, **six mentions remained across two of the five reviews**: four dates, one time and one organization. I corrected the hospital reference to an organization and removed an abbreviation that did not help the analysis. Dates and durations can give a manager clues for follow-up, but the extraction does not validate or count incidents.

### Unit 4: Sentiment analysis

I used VADER to score positive, neutral and negative wording and an overall compound score. The original lab used the pilot input; the table and chart below extend the comparison using the saved sentiment scores from the larger hospital export. One-star comments averaged **−0.361** and five-star comments averaged **+0.631**. A patient experience team can use tone to prioritize comments for review, including comments whose tone and rating appear to disagree.

### Unit 5: Topic modeling

I counted words, downweighted terms that appeared in many comments with TF-IDF, and used LDA to identify groups of related terms. I tried different numbers of topics and retained three for the full set. I named them after inspecting the words and example comments.

| Topic assigned most strongly by the model | Reviews |
|---|---:|
| Treatment and coordination | 41 |
| Care quality and communication | 55 |
| Staff conduct and care experiences | 52 |

I also looked separately at the 44 reviews with the highest negative sentiment scores and the 44 with the highest positive scores. The negative subset emphasized staff conduct, trust, pain and time; the positive subset included examples of attentive staff and appreciation for care. The topics overlap and the counts are strongest assignments, not numbers of complaints. This gives a manager a way to organize feedback while preserving examples of both praise and concern.

### Unit 6: Text summarization

I compared TextRank, which selects existing wording, with Pegasus, which writes a shorter version. The selected reviews averaged the following lengths (rounded words):

| Selected group | Original | TextRank | Pegasus |
|---|---:|---:|---:|
| 10 long five-star reviews | 118 | 26 | 18 |
| 10 long one-star reviews | 344 | 34 | 22 |

Pegasus was shorter in this sample. In one example it summarized dissatisfaction with surgery care but omitted the specific concern about pain management that TextRank preserved. A manager could use summaries for a quick scan and check the original before logging a complaint. These lengths describe the selected long reviews, not typical reviews across all 148 comments.

### Unit 7: Ask questions with retrieval-augmented generation

Without the reviews, the model gave general suggestions for finding patient feedback. With the reviews, MiniLM matched the question to relevant comments and Qwen answered from the selected text. I tested questions about the hospital overall, emergency waits, staff communication and positive experiences. Checking the cited text uncovered a mistake: the model attributed waiting and cleanliness concerns to **review 95**, which praised the hospital. Those concerns came from **review 140**, a four-star review that also praised staff.

For a billing question, the model reported 4 mentions when given five reviews and 19 when given thirty. A keyword search matched 14 of all 148 written reviews, including 13 of 82 one- or two-star comments. The retrieval results and the keyword rule use different coverage and definitions. The 14 matches include broad terms such as insurance or cost and do not establish a complaint total. Use retrieval to find examples, verify each cited claim, and use a consistent rule with human review for reporting counts.

## How text and numerical analysis work together

I paired each written review’s **VADER compound score** with its **numeric star rating**. Across 148 complete pairs, **Spearman’s rank correlation was 0.655**. Higher ratings generally accompanied more positive wording, with exceptions.

| Stars | Written reviews | Mean VADER compound |
|---|---:|---:|
| 1 | 76 | −0.361 |
| 2 | 6 | +0.298 |
| 3 | 5 | −0.146 |
| 4 | 4 | +0.121 |
| 5 | 57 | +0.631 |

![VADER compound scores by star rating](figures/sentiment-by-stars.png)

The ratings show the overall pattern. The comments explain the exceptions. For example, the four-star reviewer praised the care team and still reported an ER wait and a room that looked unclean. If the hospital reviewed only low-star feedback, it could overlook that account. The middle-rating groups are small, so their means can shift substantially with a few reviews. Treat the correlation as descriptive, and read comments before interpreting unusual scores.

## Conclusion and operational next steps

1. **Preserve practices patients value.** Have the patient experience team collect examples of clear explanations and use them in staff coaching.
2. **Investigate reported delays and cleanliness concerns.** Have operations compare review themes with internal wait-time and housekeeping records to see whether an issue recurs and where.
3. **Build a checked feedback process.** Use retrieval to surface relevant examples, have a person verify each important claim against the original, and define categories before reporting frequencies across the full eligible dataset.

## Running the notebook

The aggregate walkthrough runs with Python and pandas and needs no private data. Keep local inputs outside the repository, or in the ignored `private/` folder. To rerun the text analysis locally, supply `private/pilot.csv` with the early five-review export and `private/reviews.csv` with the expanded hospital export. Both need only `rating` and `snippet`. Turn on `RUN_TEXT` for local text analysis; install NLTK, scikit-learn and spaCy with its English model. Turn on `RUN_MODELS` for the optional advanced sections, which also require PyTextRank, the spaCy large English model, PyTorch, Transformers, SentencePiece and Sentence Transformers. The advanced reruns need model downloads and may benefit from a GPU. Saved aggregate results document the original runs and the recalculation from the supplied sentiment export. Model results may vary across environments.
