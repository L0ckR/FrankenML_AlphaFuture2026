Task type: regression. Target: `runtime_ms`. Primary metric: rmse.
Predict mean execution time in milliseconds from the 14 supplied kernel configuration parameters. The four repeated runtime measurements define the target and are not predictors. The evaluation metric is RMSE in raw milliseconds.
The `configuration_group` column defines non-predictive validation groups. Keep whole groups together in validation; exclude that column and row_id from all predictors. Learn preprocessing only from the training portion of each split.
Files: data/train.csv (training targets), data/test.csv (targets absent), data/data_dictionary.csv, data/sample_submission.csv.
Write submission.csv with exactly columns row_id,runtime_ms, in the supplied test/template row order.
