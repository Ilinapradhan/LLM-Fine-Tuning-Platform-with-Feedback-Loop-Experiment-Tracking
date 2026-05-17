pipeline {
    agent any
    
    environment {
        DB_URL = "postgresql://user:password@localhost:5432/llm_feedback"
    }
    
    triggers {
        cron('H 2 * * *') // Run every night at 2 AM
    }
    
    stages {
        stage('Check Threshold') {
            steps {
                script {
                    echo "Checking if enough error data is collected..."
                    // Mock check: normally would query postgres count
                }
            }
        }
        
        stage('Data Extraction') {
            steps {
                sh 'python src/data_pipeline/extract.py'
            }
        }
        
        stage('Train Model') {
            steps {
                sh 'python src/training/train.py'
            }
        }
        
        stage('Evaluate') {
            steps {
                sh 'python src/evaluation/evaluate.py'
            }
        }
        
        stage('Deploy') {
            steps {
                script {
                    echo "Evaluation passed. Deploying new adapters."
                    sh 'docker-compose restart api'
                }
            }
        }
    }
    
    post {
        failure {
            echo "Pipeline failed. Check evaluation scores or errors."
        }
    }
}
