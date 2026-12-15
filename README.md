# Real-Time Ad Recommendation with Redis and XGBoost

A shopper opens two phones, adds one to their cart, and scrolls to a sponsored placement. Which ad should appear there?

This project connects a browser-based storefront to a Python recommendation service. **XGBoost estimates the shopper’s interest in a product category. Redis keeps their recent activity ready for scoring.** The storefront uses both to serve an ad while the shopper is still browsing.

## Why this project matters

A shopper’s interests can change during a single visit. Someone who starts by browsing laptops may switch to phones a minute later. A recommendation based only on yesterday’s history would miss that change.

The engineering challenge is to turn new events into the **same features the model saw during training**, quickly enough to use them when an ad placement appears. This project implements both sides of that problem. It trains on historical sessions, reconstructs the features in Redis during a live session, and tests that the offline and online calculations agree.

## What the model predicts

For each decision time and candidate category, the classifier answers:

> Given the shopper’s activity so far, what is the probability that they will add to cart or purchase in this category within the next 30 minutes?

One training example represents one **decision time and candidate category**. Its label is `1` when a qualifying cart or purchase occurs in the following 30 minutes. Its seven features use only events recorded before the decision.

| Feature | What it measures |
|---|---|
| Session category views | How many times the shopper viewed this category during the current session |
| Time since last category view | Seconds since the most recent view of the category in this session |
| Category share of session views | The fraction of all session views belonging to this category |
| Session carts | Total add-to-cart events in the session |
| User category views | The user’s previous views of this category across observed sessions |
| Recent category popularity | Views of the category across users during the preceding hour |
| Mean viewed category price | Average available price of items viewed in this category during the session |

## Architecture

| Component | Responsibility |
|---|---|
| **Frontend · HTML, CSS, JavaScript** | Displays a scrollable product feed, cart, and sponsored placements. Sends shopping actions to the backend and requests an ad when a placement becomes visible. The browser also handles camera and microphone permission. |
| **Backend · Python** | Runs the local HTTP server from notebook 08. Receives browser events, updates Redis, builds feature rows, calls the saved classifier, and returns the selected ad to the browser. |
| **Online feature store · Redis** | Stores recent events in a stream, session and user counters in hashes, and popularity and ad rankings in sorted sets. It also tracks recent impressions, feedback, and request receipts. |
| **Intent model · XGBoost** | Runs in the Python backend. The classifier returns a positive-class probability for each category with training support. A separate ranker provides an offline comparison. |
| **Camera and voice · YOLO and faster-whisper** | Convert a confirmed object detection or a spoken keyword into a category-level event that can enter the existing recommendation pipeline. |

## How the storefront serves an ad

1. **The shopper views a phone.** JavaScript sends the interaction to the Python backend. The backend records a `view` event with the user, session, category, timestamp, and source.
2. **Redis updates the session.** The event increments the phone-view count, updates the last-view time, and contributes to recent phone popularity. A stable event ID protects against counting the same event twice.
3. **A sponsored placement becomes visible.** The browser requests an ad. The backend reads the current feature values from Redis in the same order used for training.
4. **Python scores intent.** For supported categories, the backend calls `XGBClassifier.predict_proba()`. Categories without sufficient training outcomes receive a catalog and popularity fallback score.
5. **The recommender selects an eligible ad.** In the storefront demo, the current browsing or sensor category determines which ads are eligible. Ads in that category share an intent score. Their base scores, prior feedback, and repeat eligibility determine which creative appears.
6. **The browser displays the result.** Redis records the impression and a request receipt. The backend returns the selected product card. **Skip** lowers that ad’s preference for the session, while **Useful** raises it.

This distinction matters when interpreting the demo. Seeing a phone ad after opening a phone illustrates the storefront’s **context rule**. The evidence that XGBoost learned to predict future shopping behavior comes from the **held-out test results** below.

## Camera and voice input

The demo supports **laptop, cell phone, book, bottle, and backpack**.

- **Camera:** YOLO detects an eligible object. The same category must win for three consecutive processed frames at confidence of at least `0.50` before the backend records a view with `source=camera`.
- **Voice:** The shopper presses **Speak** and says, for example, “I’m looking for a book” or “Je cherche un livre.” Faster-whisper transcribes the clip locally. A fixed English/French keyword mapper extracts the category, and the backend records a view with `source=voice`.
- **Storage:** Redis receives the derived category, event source, and session metadata. A separate signal key expires after 30 seconds. The recorded view follows the normal session-history retention rules. Raw audio, transcripts, and camera frames are excluded from Redis.

Phones and laptops had observed positive training examples. Books, bottles, and backpacks demonstrate the fallback route. Camera and voice events are treated as simulated views, a rule introduced for the demo rather than a relationship learned from the dataset.

## Notebooks

| Notebook | Purpose |
|---|---|
| [01 · Data exploration](01_data_exploration.ipynb) | Read one month of REES46 data in chunks, sample whole users, and inspect events, prices, brands, and category coverage. |
| [02 · Feature engineering](02_feature_engineering.ipynb) | Build decision–category examples, calculate seven historical features, create future labels, and check for leakage across chronological splits. |
| [03 · Training and evaluation](03_training_evaluation.ipynb) | Train an `XGBClassifier` and an `XGBRanker`. Compare both with recent category popularity on a future test period. |
| [04 · Redis feature store](04_redis_layer.ipynb) | Implement event ingestion, feature reads, and expiry rules. Replay historical events to verify offline and online feature parity. |
| [05 · Ads and recommender](05_ads_and_recommender.ipynb) | Build the ad catalog, route categories to the classifier or fallback, apply feedback and repeat rules, and benchmark recommendation latency. |
| [06 · Camera input](06_camera_signal.ipynb) | Detect supported objects with YOLO and turn confirmed detections into category views. |
| [07 · Voice input](07_voice_signal.ipynb) | Capture push-to-talk speech, map English and French keywords to categories, and send voice-derived views to Redis. |
| [08 · Interactive shopping storefront](08_shopping_storefront.ipynb) | Launch the localhost frontend and Python backend. Browse products, use the cart, interact with sponsored placements, and try camera or voice input. |

## Results

The evaluation used October 2019 shopping activity. The first 20 days were used for training, the next five for validation, and the remaining days for testing. Decisions whose 30-minute label windows crossed a split boundary were excluded.

| Measurement | Result |
|---|---:|
| Sampled shopping events | 432,291 |
| Decision–category examples across all splits | 2,158,780 |
| Decisions evaluated in the future test period | 78,223 |
| Classifier average precision | 0.3614 |
| Recent-popularity baseline average precision | 0.0450 |
| Offline/online feature values checked | 4,200 across 120 decisions |
| Median local recommendation latency | 9.47 ms |
| 95th-percentile local recommendation latency | 11.81 ms |

The classifier achieved about **8× the baseline average precision**. The latency benchmark measured 100 warmed-up local recommendation requests, including Redis feature reads, model inference, ad selection, and impression recording. Browser rendering, camera inference, and speech transcription were outside that measurement.

## Run locally

1. Open the repository in PyCharm or Jupyter using a Python 3.10+ environment.
2. Download and extract `2019-Oct.csv` from the [REES46 e-commerce behavior dataset on Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store). Set `RAW` in notebook 01 to the CSV location.
3. Run notebooks **01–03** in order to generate the sampled data, feature tables, and trained models.
4. Start Docker Desktop. Create a local Redis container with `docker run --name redis-recommender -p 127.0.0.1:6379:6379 -d redis:7`. For later sessions, use `docker start redis-recommender`. Verify it with `docker exec redis-recommender redis-cli ping`; the expected response is `PONG`.
5. Run notebooks **04–07** to verify Redis, ad serving, and the optional input routes.
6. Run **`08_shopping_storefront.ipynb`**, open the localhost URL it displays, and keep the notebook kernel running while using the storefront. Enable camera or microphone access in the browser when trying those controls.

## Evaluation limits

REES46 records views, carts, and purchases. It contains no ad impressions or click labels. The measured result therefore supports a claim about **predicting purchase intent**. Establishing whether these ads increase clicks or sales would require impression-level outcomes and a controlled evaluation.

## Author

**Mohammed Ayoub Hanine**  
Master’s in Machine Learning and Artificial Intelligence  
Database for Machine Learning · Academic year 2026–2027  
Supervised by **Abdlatif Elouassiri**
