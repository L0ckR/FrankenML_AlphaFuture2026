Task type: classification. Target: `topic`. Primary metric: macro_f1.
Classify the message into one of the 20 training topic labels. message is raw text with metadata headers, signatures and quoted passages removed. Predict the original string topic label. Paths, dates, authors and original message identifiers are not predictors.
The `message_group` column defines non-predictive validation groups. Keep whole groups together in validation; exclude that column and row_id from all predictors. Learn preprocessing only from the training portion of each split.
Files: data/train.csv (training targets), data/test.csv (targets absent), data/data_dictionary.csv, data/sample_submission.csv.
Write submission.csv with exactly columns row_id,topic, in the supplied test/template row order.
