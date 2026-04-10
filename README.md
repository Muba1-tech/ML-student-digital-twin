# ML Student Digital Twin

An AI-powered educational platform that predicts student performance, identifies at-risk students early, and generates personalized improvement recommendations using advanced machine learning.

![ML Student Digital Twin](https://img.shields.io/badge/ML-Student%20Digital%20Twin-blue)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![Flask](https://img.shields.io/badge/Flask-3.1+-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 Features

### For Students
- **Performance Prediction**: Get accurate predictions of your final grades based on current performance
- **Risk Assessment**: Early warning system that identifies when you might be at risk
- **Personalized Recommendations**: AI-generated study tips and improvement strategies
- **What-If Simulation**: Explore how improving certain factors could affect your grades
- **AI Chatbot Assistant**: 24/7 intelligent support for academic questions

### For Teachers
- **Class Analytics Dashboard**: Overview of entire class performance and risk distribution
- **At-Risk Student Identification**: Automatically flag students who need intervention
- **Individual Student Reports**: Detailed analysis of each student's performance
- **Automated IEP Generation**: AI-assisted Individualized Education Program drafting
- **Class Reports**: Generate comprehensive PDF reports for administration

### For Parents
- **Parent Dashboard**: Monitor your child's academic progress
- **Performance History**: Track improvements over time
- **Parent-Focused Recommendations**: Actionable insights for supporting your child

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ml-student-digital-twin.git
   cd ml-student-digital-twin
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   # Option 1: Using run.py
   python run.py

   # Option 2: Using start.py
   python start.py

   # Option 3: Direct Flask
   python backend\app.py

   # Option 4: Windows batch
   start_project.bat
   ```

4. **Access the application**
   - Open your browser and go to: http://localhost:5000

### Training Models (Required First Time)

The application requires ML models to be trained. Run this command first:

```bash
python train_models_improved.py
```

This will train and save the ML models. The application will not work until this step is completed.

To retrain with your own data:
1. Place your dataset in the dataset/ folder
2. Run: `python train_models_improved.py`

## 📁 Project Structure

```
ml-student-digital-twin/
├── backend/                    # Flask backend application
│   ├── app.py                  # Main Flask application
│   ├── ai_engine/              # ML models and AI components
│   │   ├── digital_twin.py     # Digital twin logic
│   │   ├── predictor.py        # Prediction engine
│   │   ├── trainer.py          # Model training
│   │   ├── explainer.py        # Explainable AI
│   │   ├── recommender.py      # Recommendation engine
│   │   ├── simulator.py        # What-if simulation
│   │   └── preprocessor.py     # Data preprocessing
│   ├── auth/                   # Authentication system
│   ├── analytics/              # Class analytics
│   ├── chatbot/                # AI chatbot
│   ├── database/               # Database models
│   └── reports/                # Report generation
├── frontend/                   # Web interface
│   ├── index.html              # Login page
│   ├── templates/              # Jinja2 templates
│   └── static/                 # CSS/JS assets
├── models_saved/               # Pre-trained ML models
├── dataset/                    # Sample dataset
└── requirements.txt            # Python dependencies
```

## 🛠️ Technology Stack

- **Backend**: Flask, SQLAlchemy
- **Machine Learning**: scikit-learn, XGBoost, LightGBM
- **Frontend**: HTML5, CSS3, JavaScript
- **Database**: SQLite
- **AI/ML**: Pandas, NumPy, Joblib
- **Reports**: FPDF2

## 📊 Machine Learning Models

The platform uses an ensemble of multiple ML models for robust predictions:

| Model | Description |
|-------|-------------|
| Ridge Regression | Linear model with regularization |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosting framework |
| LightGBM | Fast gradient boosting |
| Gradient Boosting | Sequential ensemble method |
| MLP Neural Network | Deep learning approach |
| Stacking Ensemble | Meta-learner combination |
| Weighted Voting | Intelligent model weighting |

## 👥 User Roles

### Student
- View personal performance predictions
- Track progress over time
- Receive personalized recommendations
- Use what-if simulation tool
- Chat with AI assistant

### Teacher
- Monitor entire class performance
- Identify at-risk students
- Generate individual and class reports
- Create IEPs with AI assistance
- View analytics dashboards

### Parent
- Monitor child's academic progress
- View performance history
- Receive parent-specific recommendations

## 🔒 Security

- Secure user authentication with Flask-Login
- Password hashing
- Session management
- Role-based access control

## 📄 API Endpoints

### Authentication
- `POST /auth/login` - User login
- `POST /auth/register` - User registration
- `GET /auth/logout` - User logout

### Student Features
- `POST /api/predict` - Run prediction
- `POST /api/simulate` - What-if simulation
- `GET /api/profile/update` - Update student profile

### Teacher Features
- `GET /api/teacher/student/<id>` - View student details
- `POST /api/teacher/report` - Generate class report
- `POST /api/teacher/iep/<id>` - Generate IEP

### Additional Features
- `POST /api/chat` - AI chatbot
- `POST /api/report/generate` - Generate student report
- `GET /api/badges` - Gamification badges
- `GET /api/peer_comparison` - Anonymous peer comparison

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Mubashirin Naaz**

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the Student Performance dataset
- Flask community for the excellent web framework
- scikit-learn team for the ML library
- All open-source contributors

## 📞 Support

For support, please open an issue in the GitHub repository or contact the maintainer.

---

⭐ **Star this repo if you find it helpful!**