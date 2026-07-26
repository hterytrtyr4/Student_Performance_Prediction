from flask import Flask, render_template, request
import pickle
import sqlite3

app = Flask(__name__)

# Load trained ML model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


# Create database and table
def create_database():
    connection = sqlite3.connect("students.db")
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attendance REAL,
            previous_marks REAL,
            study_hours REAL,
            assignments_completed REAL,
            risk TEXT,
            recommendation TEXT
        )
    """)

    connection.commit()
    connection.close()


# Create database
create_database()


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    attendance = float(request.form["attendance"])
    previous_marks = float(request.form["previous_marks"])
    study_hours = float(request.form["study_hours"])
    assignments_completed = float(
        request.form["assignments_completed"]
    )

    # Make prediction
    prediction = model.predict([[
        attendance,
        previous_marks,
        study_hours,
        assignments_completed
    ]])

    risk = prediction[0]

    # Create recommendation
    if risk == "Low":
        recommendation = (
            "Student is performing well. "
            "Keep maintaining consistent study habits."
        )

    elif risk == "Medium":
        recommendation = (
            "Student should improve attendance, "
            "study hours, and assignment completion."
        )

    else:
        recommendation = (
            "Student needs immediate academic support. "
            "Focus on improving attendance, marks, and assignments."
        )

    # Save data to database
    connection = sqlite3.connect("students.db")
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO students (
            attendance,
            previous_marks,
            study_hours,
            assignments_completed,
            risk,
            recommendation
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        attendance,
        previous_marks,
        study_hours,
        assignments_completed,
        risk,
        recommendation
    ))

    connection.commit()
    connection.close()

    return render_template(
        "index.html",
        prediction_text=f"Student Risk Level: {risk}",
        recommendation=recommendation
    )


# Dashboard
@app.route("/dashboard")
def dashboard():

    connection = sqlite3.connect("students.db")
    connection.row_factory = sqlite3.Row
    cursor = connection.cursor()

    # Get all students
    cursor.execute("SELECT * FROM students ORDER BY id DESC")
    students = cursor.fetchall()

    # Get total students
    cursor.execute("SELECT COUNT(*) FROM students")
    total_students = cursor.fetchone()[0]

    # Get Low Risk count
    cursor.execute(
        "SELECT COUNT(*) FROM students WHERE risk = 'Low'"
    )
    low_risk = cursor.fetchone()[0]

    # Get Medium Risk count
    cursor.execute(
        "SELECT COUNT(*) FROM students WHERE risk = 'Medium'"
    )
    medium_risk = cursor.fetchone()[0]

    # Get High Risk count
    cursor.execute(
        "SELECT COUNT(*) FROM students WHERE risk = 'High'"
    )
    high_risk = cursor.fetchone()[0]

    connection.close()

    return render_template(
        "dashboard.html",
        students=students,
        total_students=total_students,
        low_risk=low_risk,
        medium_risk=medium_risk,
        high_risk=high_risk
    )


# Run application
if __name__ == "__main__":
    app.run(debug=True)