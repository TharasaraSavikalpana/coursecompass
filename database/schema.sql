-- =====================================================================
-- CourseCompass — Enterprise Database Schema v2.0
-- AI-Powered Self-Learning Course Recommendation System
-- Bsc Data Science Final Project
-- =====================================================================

-- 1. Categories Table
CREATE TABLE IF NOT EXISTS Categories (
    CategoryID INTEGER PRIMARY KEY AUTOINCREMENT,
    CategoryName VARCHAR(100) NOT NULL UNIQUE
);

-- 2. Courses Table (Extended with skills, prerequisites, certification)
CREATE TABLE IF NOT EXISTS Courses (
    CourseID INTEGER PRIMARY KEY AUTOINCREMENT,
    Title VARCHAR(255) NOT NULL,
    CategoryID INTEGER NOT NULL,
    DifficultyLevel VARCHAR(50) CHECK(DifficultyLevel IN ('Beginner', 'Intermediate', 'Advanced')),
    Duration DECIMAL(5, 2) NOT NULL,
    Description TEXT,
    Platform VARCHAR(100),
    Price DECIMAL(8, 2) DEFAULT 0.0,
    Rating DECIMAL(3, 1) DEFAULT 0.0,
    Language VARCHAR(50) DEFAULT 'English',
    Instructor VARCHAR(200),
    EnrollmentCount INTEGER DEFAULT 0,
    ReviewCount INTEGER DEFAULT 0,
    CertificationType VARCHAR(100),
    ProviderInstitution VARCHAR(200),
    URL TEXT,
    LastUpdated DATETIME,
    CreatedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (CategoryID) REFERENCES Categories(CategoryID) ON DELETE RESTRICT
);

-- 3. Users Table (Extended with learning style, career info, budget)
CREATE TABLE IF NOT EXISTS Users (
    UserID INTEGER PRIMARY KEY AUTOINCREMENT,
    Name VARCHAR(150) NOT NULL,
    Email VARCHAR(150) NOT NULL UNIQUE,
    PasswordHash VARCHAR(255) NOT NULL,
    Role VARCHAR(20) DEFAULT 'User' CHECK(Role IN ('User', 'Guest')),
    SkillLevel VARCHAR(50) CHECK(SkillLevel IN ('Beginner', 'Intermediate', 'Advanced', NULL)),
    LearningStyle VARCHAR(50),
    BudgetPreference VARCHAR(50) DEFAULT 'any',
    CareerStage VARCHAR(100),
    TargetRole VARCHAR(100),
    WeeklyHours DECIMAL(4, 1) DEFAULT 5.0,
    RegistrationDate DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 4. Enrollments Table
CREATE TABLE IF NOT EXISTS Enrollments (
    EnrollmentID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    EnrollmentDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    ProgressPercentage DECIMAL(5, 2) DEFAULT 0.0 CHECK(ProgressPercentage >= 0.0 AND ProgressPercentage <= 100.0),
    CompletionStatus VARCHAR(20) DEFAULT 'In Progress' CHECK(CompletionStatus IN ('In Progress', 'Completed', 'Dropped')),
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE,
    UNIQUE(UserID, CourseID)
);

-- 5. Interactions Table (Extended with more event types)
CREATE TABLE IF NOT EXISTS Interactions (
    InteractionID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    InteractionType VARCHAR(50) NOT NULL CHECK(InteractionType IN (
        'View', 'Click', 'Save', 'Search', 'Like', 'Dislike',
        'Enrol', 'Complete', 'Bookmark', 'Share'
    )),
    Progress DECIMAL(5, 2) DEFAULT 0.0,
    SessionDuration INTEGER DEFAULT 0,
    Timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE
);

-- 6. Ratings Table (Explicit Feedback)
CREATE TABLE IF NOT EXISTS Ratings (
    RatingID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    RatingValue DECIMAL(3, 1) NOT NULL CHECK(RatingValue >= 1.0 AND RatingValue <= 5.0),
    FeedbackText TEXT,
    Timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE,
    UNIQUE(UserID, CourseID)
);

-- 7. Recommendations Table (Cached Hybrid Outputs)
CREATE TABLE IF NOT EXISTS Recommendations (
    RecommendationID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    HybridScore DECIMAL(5, 4),
    ContentScore DECIMAL(5, 4),
    CollaborativeScore DECIMAL(5, 4),
    SuitabilityLevel VARCHAR(50),
    CompletionLikelihood DECIMAL(5, 4),
    Explanation TEXT,
    PipelineVersion VARCHAR(50) DEFAULT '8-layer-hybrid',
    GeneratedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE
);

-- 8. ModelMetrics Table (Observability/Performance)
CREATE TABLE IF NOT EXISTS ModelMetrics (
    MetricID INTEGER PRIMARY KEY AUTOINCREMENT,
    PrecisionAt5 DECIMAL(5, 4),
    RecallAt5 DECIMAL(5, 4),
    NDCG DECIMAL(5, 4),
    MAP DECIMAL(5, 4),
    MRR DECIMAL(5, 4),
    CatalogCoverage DECIMAL(5, 4),
    GiniDiversity DECIMAL(5, 4),
    HitRate DECIMAL(5, 4),
    EvaluationDate DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- =====================================================================
-- NEW TABLES for Bsc-Level Features
-- =====================================================================

-- 9. Wishlist Table
CREATE TABLE IF NOT EXISTS Wishlist (
    WishlistID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    AddedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE,
    UNIQUE(UserID, CourseID)
);

-- 10. Search History Table
CREATE TABLE IF NOT EXISTS SearchHistory (
    SearchID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    Query TEXT NOT NULL,
    ResultCount INTEGER DEFAULT 0,
    SearchType VARCHAR(50) DEFAULT 'keyword',
    Timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE
);

-- 11. Learning Paths Table
CREATE TABLE IF NOT EXISTS LearningPaths (
    PathID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    GoalName VARCHAR(200) NOT NULL,
    TargetRole VARCHAR(100),
    CoursesJSON TEXT NOT NULL,
    TotalHours DECIMAL(8, 2) DEFAULT 0.0,
    EstimatedCost DECIMAL(10, 2) DEFAULT 0.0,
    EstimatedMonths DECIMAL(5, 1) DEFAULT 0.0,
    CurrentStep INTEGER DEFAULT 1,
    Status VARCHAR(50) DEFAULT 'Active' CHECK(Status IN ('Active', 'Completed', 'Paused', 'Abandoned')),
    CreatedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    UpdatedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE
);

-- 12. Course Skills Table (Many-to-Many)
CREATE TABLE IF NOT EXISTS CourseSkills (
    SkillID INTEGER PRIMARY KEY AUTOINCREMENT,
    CourseID INTEGER NOT NULL,
    SkillName VARCHAR(100) NOT NULL,
    SkillLevel VARCHAR(50) DEFAULT 'Fundamental',
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE
);

-- 13. User Skills Table
CREATE TABLE IF NOT EXISTS UserSkills (
    UserSkillID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    SkillName VARCHAR(100) NOT NULL,
    ProficiencyLevel VARCHAR(50) DEFAULT 'Beginner' CHECK(ProficiencyLevel IN ('Beginner', 'Intermediate', 'Advanced', 'Expert')),
    AcquiredDate DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    UNIQUE(UserID, SkillName)
);

-- 14. Model Versions Table (Online Learning Tracking)
CREATE TABLE IF NOT EXISTS ModelVersions (
    VersionID INTEGER PRIMARY KEY AUTOINCREMENT,
    ModelType VARCHAR(100) NOT NULL,
    VersionNumber INTEGER NOT NULL,
    MetricsJSON TEXT,
    TrainingDataSize INTEGER DEFAULT 0,
    IsActive BOOLEAN DEFAULT 0,
    TrainedDate DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 15. Agent Conversations Table (LangChain Agent History)
CREATE TABLE IF NOT EXISTS AgentConversations (
    ConversationID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER,
    MessagesJSON TEXT NOT NULL,
    ToolsUsed TEXT,
    ReasoningSteps INTEGER DEFAULT 0,
    ResponseTime DECIMAL(8, 2),
    Timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE SET NULL
);

-- 16. Feedback Signals Table (Self-Learning Pipeline)
CREATE TABLE IF NOT EXISTS FeedbackSignals (
    SignalID INTEGER PRIMARY KEY AUTOINCREMENT,
    UserID INTEGER NOT NULL,
    CourseID INTEGER NOT NULL,
    SignalType VARCHAR(50) NOT NULL CHECK(SignalType IN (
        'like', 'dislike', 'not_interested', 'enroll', 'complete', 'click', 'view'
    )),
    SignalWeight DECIMAL(4, 2) DEFAULT 0.5,
    FeaturesJSON TEXT,
    Timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE,
    FOREIGN KEY (CourseID) REFERENCES Courses(CourseID) ON DELETE CASCADE
);

-- =====================================================================
-- Indexes for heavily queried columns
-- =====================================================================
CREATE INDEX IF NOT EXISTS idx_courses_category ON Courses(CategoryID);
CREATE INDEX IF NOT EXISTS idx_courses_platform ON Courses(Platform);
CREATE INDEX IF NOT EXISTS idx_courses_difficulty ON Courses(DifficultyLevel);
CREATE INDEX IF NOT EXISTS idx_enrollments_user ON Enrollments(UserID);
CREATE INDEX IF NOT EXISTS idx_enrollments_course ON Enrollments(CourseID);
CREATE INDEX IF NOT EXISTS idx_interactions_user_course ON Interactions(UserID, CourseID);
CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON Interactions(Timestamp);
CREATE INDEX IF NOT EXISTS idx_recommendations_user ON Recommendations(UserID);
CREATE INDEX IF NOT EXISTS idx_ratings_course ON Ratings(CourseID);
CREATE INDEX IF NOT EXISTS idx_wishlist_user ON Wishlist(UserID);
CREATE INDEX IF NOT EXISTS idx_search_history_user ON SearchHistory(UserID);
CREATE INDEX IF NOT EXISTS idx_learning_paths_user ON LearningPaths(UserID);
CREATE INDEX IF NOT EXISTS idx_course_skills_course ON CourseSkills(CourseID);
CREATE INDEX IF NOT EXISTS idx_user_skills_user ON UserSkills(UserID);
CREATE INDEX IF NOT EXISTS idx_model_versions_active ON ModelVersions(IsActive);
CREATE INDEX IF NOT EXISTS idx_feedback_signals_user ON FeedbackSignals(UserID);
CREATE INDEX IF NOT EXISTS idx_feedback_signals_course ON FeedbackSignals(CourseID);
CREATE INDEX IF NOT EXISTS idx_agent_conversations_user ON AgentConversations(UserID);
