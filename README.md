# Mess Food Quality Predictor

This is my BYOP submission for the Fundamentals of AI and ML course. The project uses machine learning to predict how satisfied hostel students will be with their mess food on any given meal, based on factors like hygiene, waiting time, variety, and whether it is a special day.

I came up with this idea because I live in a hostel and the food quality varies wildly from one meal to the next. Nobody really knows why some days are great and some are terrible. I wanted to see if the data could tell us.


## What This Project Does

Given a set of observable features about a mess meal, the model predicts a taste satisfaction rating between 1 and 5. Two models are trained and compared: Linear Regression and Random Forest Regressor. Feature importance scores from the Random Forest are also used to identify which factors matter most.


## Project Files

mess_food_predictor.py is the main script that generates the dataset, runs exploratory data analysis, preprocesses the data, trains and evaluates both models, and saves the output plots.

mess_food_dataset.csv is the synthetic dataset of 500 mess meal records that gets generated when you run the script.

eda_plots.png contains four visualizations from the exploratory data analysis including the rating distribution, meal type comparison, day-of-week trends, and hygiene vs taste scatter plot.

model_results.png shows the actual vs predicted plots for both models and the feature importance chart from Random Forest.

Project_Report.docx is the full written report covering the problem, methodology, results, and insights.

README.md is this file.


## About the Dataset

Real feedback data from my hostel was not available at the scale needed for this project, so I generated a synthetic dataset of 500 records using NumPy. The data was designed to reflect realistic hostel patterns that any student would recognize from experience. Sunday specials rate higher. Longer queues bring ratings down. Hygiene is a strong predictor of how students feel about the food. Some random noise was added to avoid the data looking artificially perfect.

The features in the dataset are day_of_week, meal_type, menu_item_type, is_special_day, waiting_time_mins, quantity_sufficient, hygiene_rating, serving_temp_ok, variety_score, and taste_rating which is the target variable.


## How to Run It

Make sure you have Python 3.8 or above installed. Then install the required libraries by running the following in your terminal:

pip install pandas numpy matplotlib seaborn scikit-learn

After that, run the main script:

python mess_food_predictor.py

Once it finishes, you will find mess_food_dataset.csv, eda_plots.png, and model_results.png in the same folder. The script also prints a summary of model performance and feature importances to the terminal.


## Results

Linear Regression achieved an RMSE of 0.4419, MAE of 0.3594, and R squared of 0.8302.

Random Forest achieved an RMSE of 0.4966, MAE of 0.3890, and R squared of 0.7855.

Linear Regression performed slightly better on this dataset. The most likely reason is that the taste rating was generated using a weighted linear formula, so the underlying relationships in the data are mostly linear. Both models performed well, with prediction errors staying under half a point on a 5 point scale.

The top features by importance according to the Random Forest were hygiene_rating at 0.4439, variety_score at 0.2484, waiting_time_mins at 0.0838, is_special_day at 0.0584, and quantity_sufficient at 0.0479.

The single most important finding is that hygiene accounts for nearly 44 percent of the model's predictive power. This is something mess committees can actually act on.


## Key Takeaways

Cleanliness matters more than anything else. The model found hygiene to be the dominant factor in student satisfaction, which makes intuitive sense but is rarely treated as the top priority.

Variety matters more than cuisine type. Students are more satisfied when they feel the menu offers options, regardless of whether it is South Indian or North Indian food.

Waiting time has a real negative effect. Even small reductions in queue time can improve how students rate their overall meal experience.

Special day meals are worth investing in. The data shows they consistently get higher ratings and likely improve the general perception of the mess.


## What I Would Do Next

If I had more time, I would deploy a Google Form to collect real feedback from students in my hostel over a full semester. With real data the model would be far more meaningful. I would also look into building a simple dashboard where mess committee members could enter their daily meal details and see a predicted satisfaction score along with suggestions on what to improve.


## Technologies Used

This project was built in Python using pandas for data handling, numpy for data generation, scikit-learn for preprocessing and modeling, matplotlib and seaborn for visualizations.


## Note on AI Assistance

I used Claude (an AI assistant by Anthropic) to help structure parts of this project, including generating the initial code skeleton and the report template. All the ideas, feature decisions, problem framing, and interpretation of results are my own. The project was reviewed and understood by me before submission.
