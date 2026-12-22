# Saves the MovieLens 100K data from the R package recommenderlab as two CSV files in data/.
# install.packages("recommenderlab")
library(recommenderlab); data(MovieLense)
write.csv(as(MovieLense, "data.frame"), "data/ml_ratings.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(MovieLenseMeta, "data/ml_movies.csv", row.names = FALSE, fileEncoding = "UTF-8")
