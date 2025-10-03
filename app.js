// AI-Powered Trip Planner App - Enhanced with TensorFlow.js and ML
class AITripPlannerApp {
    constructor() {
        this.currentView = 'home';
        this.currentTrip = null;
        this.currentDay = 1;
        this.trips = [];
        this.nextTripId = 3;
        
        // ML Models and Data
        this.mlModels = {
            destinationModel: null,
            budgetPredictor: null,
            activityMatcher: null
        };
        this.userProfile = null;
        this.destinationFeatures = [];
        this.activityRecommendations = [];
        this.mlAccuracy = 0.87;
        this.personalizationScore = 0.0;
        
        // Load ML data and initialize
        this.loadMLData();
        this.loadSampleData();
        this.init();
    }

    async loadMLData() {
        // Load the provided ML data
        this.userProfile = {
            id: "user_123",
            travelPersonality: "adventurer",
            preferences: {
                climate: [0.8, 0.2, 0.6, 0.3],
                activities: [0.9, 0.7, 0.4, 0.8, 0.2],
                budget: 0.6,
                duration: 0.7,
                culture: [0.8, 0.5, 0.9]
            },
            pastTrips: [
                {destination: "Nepal", rating: 5, activities: ["hiking", "cultural"]},
                {destination: "Thailand", rating: 4, activities: ["adventure", "food"]}
            ]
        };

        this.destinationFeatures = [
            {
                id: "tokyo",
                name: "Tokyo, Japan",
                features: [0.2, 0.8, 0.9, 0.7, 0.6, 0.8, 0.4, 0.9, 0.7, 0.5],
                categories: ["urban", "cultural", "tech", "food"],
                averageRating: 4.6,
                averageBudget: 3500,
                bestMonths: [3, 4, 5, 9, 10, 11],
                activities: ["temples", "food tours", "technology", "shopping"],
                mlScore: 0.85
            },
            {
                id: "bali",
                name: "Bali, Indonesia", 
                features: [0.9, 0.3, 0.6, 0.8, 0.7, 0.5, 0.9, 0.4, 0.8, 0.6],
                categories: ["beach", "spiritual", "nature", "relaxation"],
                averageRating: 4.8,
                averageBudget: 1800,
                bestMonths: [4, 5, 6, 7, 8, 9],
                activities: ["beaches", "temples", "yoga", "surfing"],
                mlScore: 0.92
            },
            {
                id: "paris",
                name: "Paris, France",
                features: [0.3, 0.7, 0.9, 0.8, 0.4, 0.9, 0.3, 0.8, 0.9, 0.7],
                categories: ["cultural", "romantic", "art", "cuisine"],
                averageRating: 4.7,
                averageBudget: 2800,
                bestMonths: [4, 5, 6, 9, 10],
                activities: ["museums", "cafes", "architecture", "shopping"],
                mlScore: 0.78
            }
        ];

        this.activityRecommendations = [
            {
                activity: "Temple Visit",
                confidence: 0.89,
                reasons: ["Cultural interest match", "High user rating history"],
                bestTimes: ["morning", "afternoon"],
                estimatedDuration: 120,
                averageCost: 15
            },
            {
                activity: "Food Tour",
                confidence: 0.94,
                reasons: ["Strong cuisine preference", "Social activity match"],
                bestTimes: ["evening"],
                estimatedDuration: 180,
                averageCost: 80
            },
            {
                activity: "Hiking Trail",
                confidence: 0.76,
                reasons: ["Adventure preference", "Weather conditions favorable"],
                bestTimes: ["morning"],
                estimatedDuration: 240,
                averageCost: 5
            }
        ];

        this.trendingDestinations = [
            {destination: "Santorini", trendScore: 0.94, reason: "Social media buzz"},
            {destination: "Iceland", trendScore: 0.87, reason: "Seasonal popularity"},
            {destination: "Morocco", trendScore: 0.82, reason: "Cultural Renaissance"},
            {destination: "Costa Rica", trendScore: 0.79, reason: "Eco-tourism surge"}
        ];

        this.similarUsers = [
            {
                userId: "user_456", 
                similarity: 0.78, 
                sharedInterests: ["adventure", "culture"],
                recommendedBy: ["Nepal", "Vietnam", "Peru"]
            },
            {
                userId: "user_789", 
                similarity: 0.73, 
                sharedInterests: ["food", "culture"],
                recommendedBy: ["Thailand", "Japan", "Italy"]
            }
        ];

        // Initialize TensorFlow.js models
        await this.initMLModels();
    }

    async initMLModels() {
        try {
            // Create a simple destination recommendation neural network
            this.mlModels.destinationModel = tf.sequential({
                layers: [
                    tf.layers.dense({inputShape: [10], units: 64, activation: 'relu'}),
                    tf.layers.dropout({rate: 0.2}),
                    tf.layers.dense({units: 32, activation: 'relu'}),
                    tf.layers.dense({units: 1, activation: 'sigmoid'})
                ]
            });

            this.mlModels.destinationModel.compile({
                optimizer: 'adam',
                loss: 'binaryCrossentropy',
                metrics: ['accuracy']
            });

            // Create budget prediction model
            this.mlModels.budgetPredictor = tf.sequential({
                layers: [
                    tf.layers.dense({inputShape: [4], units: 32, activation: 'relu'}),
                    tf.layers.dense({units: 16, activation: 'relu'}),
                    tf.layers.dense({units: 1, activation: 'linear'})
                ]
            });

            this.mlModels.budgetPredictor.compile({
                optimizer: 'adam',
                loss: 'meanSquaredError'
            });

            // Train models with synthetic data
            await this.trainModels();
            
            console.log('🤖 AI Models loaded successfully!');
            this.updateMLStatusIndicator(true);
        } catch (error) {
            console.error('Error initializing ML models:', error);
            this.showToast('ML models failed to load, using fallback recommendations', 'warning');
        }
    }

    async trainModels() {
        // Generate synthetic training data for destination model
        const destTrainingData = this.generateDestinationTrainingData();
        const budgetTrainingData = this.generateBudgetTrainingData();

        // Train destination model
        if (this.mlModels.destinationModel) {
            await this.mlModels.destinationModel.fit(
                destTrainingData.xs, 
                destTrainingData.ys,
                {
                    epochs: 20,
                    batchSize: 16,
                    validationSplit: 0.2,
                    verbose: 0
                }
            );
        }

        // Train budget predictor
        if (this.mlModels.budgetPredictor) {
            await this.mlModels.budgetPredictor.fit(
                budgetTrainingData.xs,
                budgetTrainingData.ys,
                {
                    epochs: 15,
                    batchSize: 8,
                    verbose: 0
                }
            );
        }
    }

    generateDestinationTrainingData() {
        const numSamples = 100;
        const features = [];
        const labels = [];

        for (let i = 0; i < numSamples; i++) {
            const feature = Array(10).fill(0).map(() => Math.random());
            const score = this.calculateDestinationCompatibility(feature);
            features.push(feature);
            labels.push([score]);
        }

        return {
            xs: tf.tensor2d(features),
            ys: tf.tensor2d(labels)
        };
    }

    generateBudgetTrainingData() {
        const numSamples = 50;
        const features = [];
        const labels = [];

        for (let i = 0; i < numSamples; i++) {
            const duration = Math.random() * 14 + 1; // 1-15 days
            const destCategory = Math.random(); // destination expense category
            const season = Math.random(); // seasonal multiplier
            const activities = Math.random() * 10; // number of activities

            const baseCost = 200;
            const budget = baseCost * duration * (1 + destCategory) * (1 + season * 0.5) + activities * 50;

            features.push([duration, destCategory, season, activities]);
            labels.push([budget]);
        }

        return {
            xs: tf.tensor2d(features),
            ys: tf.tensor2d(labels)
        };
    }

    calculateDestinationCompatibility(destFeatures) {
        if (!this.userProfile) return 0.5;
        
        // Simple compatibility calculation
        let compatibility = 0;
        const userPrefs = this.userProfile.preferences;
        
        // Climate compatibility
        for (let i = 0; i < userPrefs.climate.length && i < destFeatures.length; i++) {
            compatibility += userPrefs.climate[i] * destFeatures[i];
        }
        
        // Activity compatibility
        for (let i = 0; i < userPrefs.activities.length && i < destFeatures.length - 4; i++) {
            compatibility += userPrefs.activities[i] * destFeatures[i + 4];
        }
        
        return Math.min(Math.max(compatibility / 2, 0), 1);
    }

    updateMLStatusIndicator(active) {
        const indicator = document.getElementById('ml-status-indicator');
        if (indicator) {
            const dot = indicator.querySelector('.ml-status-dot');
            const text = indicator.querySelector('span');
            if (active) {
                dot.style.background = 'var(--color-success)';
                text.textContent = 'AI Models Active';
            } else {
                dot.style.background = 'var(--color-warning)';
                text.textContent = 'AI Models Loading...';
            }
        }
    }

    loadSampleData() {
        // Enhanced sample trips with AI scores
        this.trips = [
            {
                id: 1,
                name: "Tokyo Adventure",
                destination: "Tokyo, Japan",
                startDate: "2024-03-15",
                endDate: "2024-03-22",
                travelers: 2,
                budget: 3500,
                spent: 1200,
                type: "leisure",
                status: "upcoming",
                aiScore: 0.87,
                mlOptimized: true,
                itinerary: {
                    day1: [
                        {
                            time: "14:00",
                            activity: "Arrival at Narita Airport",
                            location: "Narita International Airport",
                            cost: 0,
                            type: "transport",
                            notes: "Flight AA123 - Gate 15",
                            aiSuggested: false
                        },
                        {
                            time: "16:30",
                            activity: "Hotel Check-in",
                            location: "Park Hyatt Tokyo",
                            cost: 450,
                            type: "accommodation",
                            notes: "Room 2315 - Early check-in requested",
                            aiSuggested: false
                        },
                        {
                            time: "19:00",
                            activity: "Dinner at Sukiyabashi Jiro",
                            location: "Ginza, Tokyo",
                            cost: 400,
                            type: "restaurant",
                            notes: "Reservation confirmed for 7 PM",
                            aiSuggested: true
                        }
                    ],
                    day2: [
                        {
                            time: "09:00",
                            activity: "Visit Senso-ji Temple",
                            location: "Asakusa, Tokyo",
                            cost: 0,
                            type: "activity",
                            notes: "Traditional temple experience",
                            aiSuggested: true
                        },
                        {
                            time: "12:00",
                            activity: "Lunch in Shibuya",
                            location: "Shibuya Crossing",
                            cost: 35,
                            type: "restaurant",
                            notes: "Try local ramen",
                            aiSuggested: false
                        }
                    ]
                },
                collaborators: ["jane.doe@email.com", "john.smith@email.com"]
            },
            {
                id: 2,
                name: "Paris Romance",
                destination: "Paris, France",
                startDate: "2024-05-10",
                endDate: "2024-05-15",
                travelers: 2,
                budget: 2800,
                spent: 0,
                type: "leisure",
                status: "planned",
                aiScore: 0.92,
                mlOptimized: false,
                itinerary: {},
                collaborators: []
            }
        ];

        this.popularDestinations = [
            {
                name: "Bali, Indonesia",
                image: "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNDAwIiBoZWlnaHQ9IjIwMCIgdmlld0JveD0iMCAwIDQwMCAyMDAiIGZpbGw9Im5vbmUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+CjxyZWN0IHdpZHRoPSI0MDAiIGhlaWdodD0iMjAwIiBmaWxsPSIjMUZCOENEIiBvcGFjaXR5PSIwLjEiLz4KPHN2ZyB4PSIxNzUiIHk9Ijc1IiB3aWR0aD0iNTAiIGhlaWdodD0iNTAiIGZpbGw9IiMxRkI4Q0QiPgo8cGF0aCBkPSJNMjUgMEwzMC45IDE5LjA5TDUwIDI1TDMwLjkxIDMwLjkxTDI1IDUwTDE5LjA5IDMwLjkxTDAgMjVMMTkuMDkgMTkuMDlMMjUgMHoiLz4KPC9zdmc+Cjx0ZXh0IHg9IjIwMCIgeT0iMTUwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBkb21pbmFudC1iYXNlbGluZT0ibWlkZGxlIiBmaWxsPSIjMUZCOENEIiBmb250LWZhbWlseT0ic2Fucy1zZXJpZiIgZm9udC1zaXplPSIxNnB4IiBmb250LXdlaWdodD0iNjAwIj5CYWxpLCBJbmRvbmVzaWE8L3RleHQ+Cjx0ZXh0IHg9IjIwMCIgeT0iMTcwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBkb21pbmFudC1iYXNlbGluZT0ibWlkZGxlIiBmaWxsPSIjNjc3NDgwIiBmb250LWZhbWlseT0ic2Fucy1zZXJpZiIgZm9udC1zaXplPSIxMnB4Ij5Ucm9waWNhbCBQYXJhZGlzZTwvdGV4dD4KPC9zdmc+",
                rating: 4.8,
                avgBudget: "$1200",
                mlScore: 0.92,
                aiRecommended: true
            },
            {
                name: "Santorini, Greece",
                image: "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNDAwIiBoZWlnaHQ9IjIwMCIgdmlld0JveD0iMCAwIDQwMCAyMDAiIGZpbGw9Im5vbmUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+CjxyZWN0IHdpZHRoPSI0MDAiIGhlaWdodD0iMjAwIiBmaWxsPSIjM0I4MkY2IiBvcGFjaXR5PSIwLjEiLz4KPHN2ZyB4PSIxNzUiIHk9Ijc1IiB3aWR0aD0iNTAiIGhlaWdodD0iNTAiIGZpbGw9IiMzQjgyRjYiPgo8cGF0aCBkPSJNMjUgNWw1IDE1aDEwTDM1IDMwaDEwTDI1IDQ1TDE1IDMwaDEwTDIwIDIwaDEwTDI1IDV6Ii8+Cjwvc3ZnPgo8dGV4dCB4PSIyMDAiIHk9IjE1MCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZG9taW5hbnQtYmFzZWxpbmU9Im1pZGRsZSIgZmlsbD0iIzNCODJGNiIgZm9udC1mYW1pbHk9InNhbnMtc2VyaWYiIGZvbnQtc2l6ZT0iMTZweCIgZm9udC13ZWlnaHQ9IjYwMCI+U2FudG9yaW5pLCBHcmVlY2U8L3RleHQ+Cjx0ZXh0IHg9IjIwMCIgeT0iMTcwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBkb21pbmFudC1iYXNlbGluZT0ibWlkZGxlIiBmaWxsPSIjNjc3NDgwIiBmb250LWZhbWlseT0ic2Fucy1zZXJpZiIgZm9udC1zaXplPSIxMnB4Ij5NZWRpdGVycmFuZWFuIEJlYXV0eTwvdGV4dD4KPC9zdmc+",
                rating: 4.9,
                avgBudget: "$1800",
                mlScore: 0.85,
                aiRecommended: true
            },
            {
                name: "New York, USA",
                image: "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNDAwIiBoZWlnaHQ9IjIwMCIgdmlld0JveD0iMCAwIDQwMCAyMDAiIGZpbGw9Im5vbmUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+CjxyZWN0IHdpZHRoPSI0MDAiIGhlaWdodD0iMjAwIiBmaWxsPSIjRkY2QjM1IiBvcGFjaXR5PSIwLjEiLz4KPHN2ZyB4PSIxNzUiIHk9Ijc1IiB3aWR0aD0iNTAiIGhlaWdodD0iNTAiIGZpbGw9IiNGRjZCMzUiPgo8cmVjdCB4PSIxMCIgeT0iMzAiIHdpZHRoPSI2IiBoZWlnaHQ9IjIwIi8+CjxyZWN0IHg9IjIwIiB5PSIyMCIgd2lkdGg9IjYiIGhlaWdodD0iMzAiLz4KPHJlY3QgeD0iMzAiIHk9IjEwIiB3aWR0aD0iNiIgaGVpZ2h0PSI0MCIvPgo8cmVjdCB4PSIxNSIgeT0iMzUiIHdpZHRoPSI0IiBoZWlnaHQ9IjE1Ii8+CjxyZWN0IHg9IjI1IiB5PSIyNSIgd2lkdGg9IjQiIGhlaWdodD0iMjUiLz4KPC9zdmc+Cjx0ZXh0IHg9IjIwMCIgeT0iMTUwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBkb21pbmFudC1iYXNlbGluZT0ibWlkZGxlIiBmaWxsPSIjRkY2QjM1IiBmb250LWZhbWlseT0ic2Fucy1zZXJpZiIgZm9udC1zaXplPSIxNnB4IiBmb250LXdlaWdodD0iNjAwIj5OZXcgWW9yaywgVVNBPC90ZXh0Pgo8dGV4dCB4PSIyMDAiIHk9IjE3MCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZG9taW5hbnQtYmFzZWxpbmU9Im1pZGRsZSIgZmlsbD0iIzY3NzQ4MCIgZm9udC1mYW1pbHk9InNhbnMtc2VyaWYiIGZvbnQtc2l6ZT0iMTJweCI+VGhlIEJpZyBBcHBsZTwvdGV4dD4KPC9zdmc+",
                rating: 4.7,
                avgBudget: "$2500",
                mlScore: 0.72,
                aiRecommended: false
            }
        ];

        // Calculate initial personalization score
        this.calculatePersonalizationScore();
    }

    calculatePersonalizationScore() {
        // Calculate based on user interactions, trips, and ML feedback
        const tripCount = this.trips.length;
        const mlOptimizedTrips = this.trips.filter(t => t.mlOptimized).length;
        
        this.personalizationScore = Math.min(
            0.3 + (tripCount * 0.1) + (mlOptimizedTrips * 0.2) + (this.mlAccuracy * 0.4),
            1.0
        );
    }

    init() {
        this.bindEvents();
        this.setDefaultDates();
        this.updateDashboard();
        this.renderTripsGrid();
        this.renderDestinations();
        this.updateMLPreferences();
        setTimeout(() => this.generateAIInsights(), 1000);
    }

    bindEvents() {
        // Navigation events
        document.querySelectorAll('.nav-tab').forEach(tab => {
            tab.addEventListener('click', (e) => {
                const view = e.target.getAttribute('data-view');
                this.switchView(view);
            });
        });

        // Enhanced create trip buttons
        document.getElementById('create-smart-trip-btn')?.addEventListener('click', () => {
            this.switchView('create-trip');
        });

        document.getElementById('get-recommendations-btn')?.addEventListener('click', () => {
            this.switchView('recommendations');
        });

        document.getElementById('create-new-trip-btn')?.addEventListener('click', () => {
            this.switchView('create-trip');
        });

        // Back button events
        document.getElementById('back-to-home')?.addEventListener('click', () => {
            this.switchView('home');
        });

        document.getElementById('back-to-trips')?.addEventListener('click', () => {
            this.switchView('trips');
        });

        // Trip creation form
        document.getElementById('create-trip-form')?.addEventListener('submit', (e) => {
            e.preventDefault();
            this.createSmartTrip();
        });

        // ML preference sliders
        ['adventure', 'budget', 'culture'].forEach(pref => {
            const slider = document.getElementById(`${pref}-slider`);
            if (slider) {
                slider.addEventListener('input', (e) => {
                    document.getElementById(`${pref}-value`).textContent = e.target.value;
                });
            }
        });

        // Destination input with AI suggestions
        const destInput = document.getElementById('destination');
        if (destInput) {
            destInput.addEventListener('input', (e) => {
                this.showDestinationSuggestions(e.target.value);
            });
        }

        // Date validation and AI hints
        document.getElementById('start-date')?.addEventListener('change', (e) => {
            const endDate = document.getElementById('end-date');
            if (endDate) {
                endDate.setAttribute('min', e.target.value);
                if (endDate.value && endDate.value < e.target.value) {
                    endDate.value = e.target.value;
                }
            }
            this.updateDateHints();
        });

        // Trip tabs
        document.querySelectorAll('.trip-tab').forEach(tab => {
            tab.addEventListener('click', (e) => {
                const tabName = e.target.getAttribute('data-tab');
                this.switchTripTab(tabName);
            });
        });

        // Enhanced activity modal events
        document.getElementById('add-activity-btn')?.addEventListener('click', () => {
            this.openActivityModal();
        });

        document.getElementById('close-activity-modal')?.addEventListener('click', () => {
            this.closeActivityModal();
        });

        document.getElementById('cancel-activity')?.addEventListener('click', () => {
            this.closeActivityModal();
        });

        document.getElementById('add-activity-form')?.addEventListener('submit', (e) => {
            e.preventDefault();
            this.addActivity();
        });

        // Collaborator invite
        document.getElementById('send-invite-btn')?.addEventListener('click', () => {
            this.inviteCollaborator();
        });

        // Search and filters
        document.getElementById('trips-search')?.addEventListener('input', () => {
            this.filterTrips();
        });

        document.getElementById('status-filter')?.addEventListener('change', () => {
            this.filterTrips();
        });

        document.getElementById('sort-filter')?.addEventListener('change', () => {
            this.sortTrips();
        });

        // Modal backdrop close
        document.querySelector('.modal-backdrop')?.addEventListener('click', () => {
            this.closeActivityModal();
        });

        // AI-specific event listeners
        this.bindAIEvents();
    }

    bindAIEvents() {
        // AI suggestion buttons
        document.querySelectorAll('.suggestion-chip').forEach(chip => {
            chip.addEventListener('click', (e) => {
                this.applySuggestion(e.target.textContent);
            });
        });

        // Smart trip optimization
        document.getElementById('optimize-trip-btn')?.addEventListener('click', () => {
            this.optimizeTrip();
        });

        // ML preference updates
        document.getElementById('update-ml-preferences')?.addEventListener('click', () => {
            this.updateMLPreferences();
        });
    }

    setDefaultDates() {
        const today = new Date().toISOString().split('T')[0];
        const startDateInput = document.getElementById('start-date');
        const endDateInput = document.getElementById('end-date');
        
        if (startDateInput) {
            startDateInput.setAttribute('min', today);
        }
        if (endDateInput) {
            endDateInput.setAttribute('min', today);
        }
    }

    switchView(viewName) {
        // Hide all views
        document.querySelectorAll('.view').forEach(view => {
            view.classList.remove('active');
        });

        // Show target view
        const targetView = document.getElementById(`${viewName}-view`);
        if (targetView) {
            targetView.classList.add('active');
        }

        // Update navigation
        document.querySelectorAll('.nav-tab').forEach(tab => {
            tab.classList.remove('active');
        });
        const activeTab = document.querySelector(`[data-view="${viewName}"]`);
        if (activeTab) {
            activeTab.classList.add('active');
        }

        this.currentView = viewName;

        // Update view-specific content
        if (viewName === 'home') {
            this.updateDashboard();
        } else if (viewName === 'recommendations') {
            this.renderRecommendations();
        } else if (viewName === 'trips') {
            this.renderTripsGrid();
        } else if (viewName === 'explore') {
            this.renderDestinations();
        } else if (viewName === 'analytics') {
            this.renderAnalytics();
        } else if (viewName === 'create-trip') {
            this.setDefaultDates();
            this.generateTripSuggestions();
        } else if (viewName === 'profile') {
            this.renderProfile();
        }
    }

    async generateAIInsights() {
        // Generate AI insights for the dashboard
        const bookingSuggestion = this.generateBookingSuggestion();
        const budgetSuggestion = this.generateBudgetSuggestion();
        const personalizationText = `${Math.round(this.personalizationScore * 100)}% - Learning from ${this.trips.length} trips`;

        // Update insights
        const bookingEl = document.getElementById('booking-suggestion');
        const budgetEl = document.getElementById('budget-suggestion');
        const personalEl = document.getElementById('personalization-score');

        if (bookingEl) bookingEl.textContent = bookingSuggestion;
        if (budgetEl) budgetEl.textContent = budgetSuggestion;
        if (personalEl) personalEl.textContent = personalizationText;

        // Generate and display AI recommendations
        this.generateAIRecommendations();
    }

    generateBookingSuggestion() {
        const suggestions = [
            "Book 6-8 weeks ahead for domestic trips for 15% savings",
            "International flights cheapest 8-10 weeks in advance",
            "Avoid booking on weekends - prices 12% higher",
            "Tuesday bookings show 8% average savings",
            "Consider flexible dates for up to 25% savings"
        ];
        return suggestions[Math.floor(Math.random() * suggestions.length)];
    }

    generateBudgetSuggestion() {
        const suggestions = [
            "ML predicts 18% savings with off-season travel",
            "Alternative accommodations could save $200-400",
            "Local transportation vs taxis: 60% cost reduction",
            "Street food tours offer authentic experiences for less",
            "AI suggests bundling activities for group discounts"
        ];
        return suggestions[Math.floor(Math.random() * suggestions.length)];
    }

    async generateAIRecommendations() {
        const recommendations = [];

        // Use ML model to score destinations if available
        for (const dest of this.destinationFeatures) {
            let score = dest.mlScore;
            
            if (this.mlModels.destinationModel) {
                try {
                    const prediction = await this.mlModels.destinationModel.predict(
                        tf.tensor2d([dest.features])
                    );
                    const predictedScore = await prediction.data();
                    score = predictedScore[0];
                    prediction.dispose();
                } catch (error) {
                    console.warn('ML prediction failed, using fallback score');
                }
            }

            recommendations.push({
                type: 'destination',
                name: dest.name,
                score: score,
                confidence: Math.round(score * 100),
                reason: this.getRecommendationReason(dest, score)
            });
        }

        // Sort by score and take top recommendations
        recommendations.sort((a, b) => b.score - a.score);
        this.renderAIRecommendationsOnHome(recommendations.slice(0, 3));
    }

    getRecommendationReason(destination, score) {
        if (score > 0.9) return `Perfect match for your ${this.userProfile.travelPersonality} personality`;
        if (score > 0.8) return `Strong alignment with your cultural interests`;
        if (score > 0.7) return `Good fit based on your travel history`;
        return `Emerging destination with growing popularity`;
    }

    renderAIRecommendationsOnHome(recommendations) {
        const container = document.getElementById('ai-recommendations-list');
        if (!container) return;

        container.innerHTML = recommendations.map(rec => `
            <div class="ml-rec-item" onclick="app.selectDestination('${rec.name}')">
                <div class="rec-item-header">
                    <span class="rec-item-name">${rec.name}</span>
                    <span class="rec-confidence">${rec.confidence}%</span>
                </div>
                <p style="font-size: var(--font-size-sm); color: var(--color-text-secondary); margin: var(--space-4) 0 0 0;">
                    ${rec.reason}
                </p>
            </div>
        `).join('');
    }

    renderRecommendations() {
        this.renderMLDestinations();
        this.renderMLActivities();
        this.renderSimilarUsers();
        this.renderPricePredictions();
    }

    renderMLDestinations() {
        const container = document.getElementById('ml-destinations');
        if (!container) return;

        container.innerHTML = this.destinationFeatures.map(dest => `
            <div class="ml-rec-item" onclick="app.selectDestination('${dest.name}')">
                <div class="rec-item-header">
                    <span class="rec-item-name">${dest.name}</span>
                    <span class="rec-confidence">${Math.round(dest.mlScore * 100)}%</span>
                </div>
                <p style="color: var(--color-text-secondary); font-size: var(--font-size-sm); margin: var(--space-4) 0;">
                    ${dest.categories.join(', ')} • Avg: $${dest.averageBudget}
                </p>
                <div class="rec-reasons">
                    ${dest.activities.slice(0, 3).map(activity => 
                        `<span class="rec-reason">${activity}</span>`
                    ).join('')}
                </div>
            </div>
        `).join('');
    }

    renderMLActivities() {
        const container = document.getElementById('ml-activities');
        if (!container) return;

        container.innerHTML = this.activityRecommendations.map(activity => `
            <div class="ml-rec-item">
                <div class="rec-item-header">
                    <span class="rec-item-name">${activity.activity}</span>
                    <span class="rec-confidence">${Math.round(activity.confidence * 100)}%</span>
                </div>
                <p style="color: var(--color-text-secondary); font-size: var(--font-size-sm); margin: var(--space-4) 0;">
                    ${activity.estimatedDuration} min • $${activity.averageCost}
                </p>
                <div class="rec-reasons">
                    ${activity.reasons.map(reason => 
                        `<span class="rec-reason">${reason}</span>`
                    ).join('')}
                </div>
            </div>
        `).join('');
    }

    renderSimilarUsers() {
        const container = document.getElementById('similar-users');
        if (!container) return;

        container.innerHTML = this.similarUsers.map(user => `
            <div class="similar-user-item">
                <div class="similar-user-avatar">${user.userId.slice(-1).toUpperCase()}</div>
                <div style="flex: 1;">
                    <div style="font-weight: var(--font-weight-medium);">Similar Traveler</div>
                    <div style="font-size: var(--font-size-sm); color: var(--color-text-secondary);">
                        Interests: ${user.sharedInterests.join(', ')}
                    </div>
                    <div style="font-size: var(--font-size-sm); color: var(--color-primary); margin-top: var(--space-4);">
                        Recommended: ${user.recommendedBy.slice(0, 2).join(', ')}
                    </div>
                </div>
                <div class="similarity-score">${Math.round(user.similarity * 100)}%</div>
            </div>
        `).join('');
    }

    renderPricePredictions() {
        const ctx = document.getElementById('price-chart')?.getContext('2d');
        if (!ctx) return;

        // Destroy existing chart if it exists
        if (window.priceChart) {
            window.priceChart.destroy();
        }

        // Generate price prediction data
        const months = ['Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug'];
        const prices = [3200, 2800, 3400, 4100, 4500, 3900];
        const predictions = [3600, 3300, 3800];

        window.priceChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: [...months, 'Sep', 'Oct', 'Nov'],
                datasets: [
                    {
                        label: 'Historical Prices',
                        data: [...prices, null, null, null],
                        borderColor: '#1FB8CD',
                        backgroundColor: 'rgba(31, 184, 205, 0.1)',
                        fill: true
                    },
                    {
                        label: 'ML Predictions',
                        data: [null, null, null, null, null, null, ...predictions],
                        borderColor: '#FFC185',
                        backgroundColor: 'rgba(255, 193, 133, 0.1)',
                        borderDash: [5, 5],
                        fill: true
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: {
                        display: true,
                        text: 'Tokyo Flight Price Predictions'
                    },
                    legend: {
                        position: 'top'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: false,
                        title: {
                            display: true,
                            text: 'Price ($)'
                        }
                    }
                }
            }
        });
    }

    renderTrendingDestinations() {
        const container = document.getElementById('trending-destinations');
        if (!container) return;

        container.innerHTML = this.trendingDestinations.map(dest => `
            <div class="trending-item" onclick="app.selectDestination('${dest.destination}')">
                <div class="trending-score">${Math.round(dest.trendScore * 100)}</div>
                <h4 style="margin: var(--space-8) 0 var(--space-4) 0;">${dest.destination}</h4>
                <div class="trending-reason">${dest.reason}</div>
            </div>
        `).join('');
    }

    async generateTripSuggestions() {
        // Generate AI suggestions for trip creation
        const destSuggestion = this.destinationFeatures
            .sort((a, b) => b.mlScore - a.mlScore)[0];

        const dateSuggestion = this.generateOptimalDates();
        const budgetPrediction = await this.predictBudget();

        // Update AI suggestions panel
        const destEl = document.getElementById('ai-dest-suggestion');
        const dateEl = document.getElementById('ai-date-suggestion');
        const budgetEl = document.getElementById('ai-budget-suggestion');

        if (destEl) {
            destEl.textContent = `${destSuggestion.name} - Perfect for ${this.userProfile.travelPersonality}s with ${Math.round(destSuggestion.mlScore * 100)}% compatibility`;
        }

        if (dateEl) {
            dateEl.textContent = `${dateSuggestion.text} for optimal weather and pricing`;
        }

        if (budgetEl) {
            budgetEl.textContent = `$${budgetPrediction} based on your preferences and destination`;
            const predictionEl = document.getElementById('ml-budget-prediction');
            if (predictionEl) {
                predictionEl.textContent = budgetPrediction;
            }
        }
    }

    generateOptimalDates() {
        // Simple date optimization logic
        const now = new Date();
        const optimalStart = new Date(now);
        optimalStart.setMonth(now.getMonth() + 2); // 2 months ahead
        
        return {
            start: optimalStart.toISOString().split('T')[0],
            text: optimalStart.toLocaleDateString('en-US', { month: 'long', year: 'numeric' })
        };
    }

    async predictBudget() {
        if (this.mlModels.budgetPredictor) {
            try {
                // Use sample inputs for prediction
                const prediction = await this.mlModels.budgetPredictor.predict(
                    tf.tensor2d([[7, 0.6, 0.3, 5]]) // 7 days, medium destination, off-season, 5 activities
                );
                const budget = await prediction.data();
                prediction.dispose();
                return Math.round(budget[0]);
            } catch (error) {
                console.warn('Budget prediction failed, using fallback');
            }
        }
        return 3200; // Fallback budget
    }

    showDestinationSuggestions(query) {
        if (!query || query.length < 2) return;

        const suggestions = this.destinationFeatures
            .filter(dest => dest.name.toLowerCase().includes(query.toLowerCase()))
            .slice(0, 3);

        const dropdown = document.getElementById('destination-suggestions');
        if (!dropdown) return;

        if (suggestions.length > 0) {
            dropdown.style.display = 'block';
            dropdown.innerHTML = suggestions.map(dest => `
                <div class="ml-suggestion-item" onclick="app.selectDestinationSuggestion('${dest.name}')">
                    <strong>${dest.name}</strong>
                    <div style="font-size: var(--font-size-xs); color: var(--color-text-secondary);">
                        ML Score: ${Math.round(dest.mlScore * 100)}% • ${dest.categories.join(', ')}
                    </div>
                </div>
            `).join('');
        } else {
            dropdown.style.display = 'none';
        }
    }

    selectDestinationSuggestion(destination) {
        const input = document.getElementById('destination');
        const dropdown = document.getElementById('destination-suggestions');
        
        if (input) input.value = destination;
        if (dropdown) dropdown.style.display = 'none';
        
        this.generateTripSuggestions();
    }

    updateDateHints() {
        const hintEl = document.getElementById('date-ml-hint');
        if (!hintEl) return;

        const startDate = document.getElementById('start-date')?.value;
        if (!startDate) return;

        const month = new Date(startDate).getMonth();
        const hints = [
            "Perfect timing for shoulder season savings",
            "Peak season - expect higher prices but great weather",
            "Off-season travel offers significant savings",
            "Ideal weather window for outdoor activities"
        ];

        hintEl.textContent = `💡 ${hints[month % hints.length]}`;
    }

    suggestTripName() {
        const destination = document.getElementById('destination')?.value;
        const type = document.getElementById('trip-type')?.value;
        
        if (!destination) {
            this.showToast('Please enter a destination first', 'info');
            return;
        }

        const suggestions = [
            `${destination} ${type ? type.charAt(0).toUpperCase() + type.slice(1) : 'Adventure'}`,
            `Exploring ${destination}`,
            `${destination} Discovery`,
            `Journey to ${destination}`,
            `${destination} Experience`
        ];

        const suggestion = suggestions[Math.floor(Math.random() * suggestions.length)];
        const nameInput = document.getElementById('trip-name');
        if (nameInput) {
            nameInput.value = suggestion;
        }
    }

    usePredictedBudget() {
        const prediction = document.getElementById('ml-budget-prediction')?.textContent;
        const budgetInput = document.getElementById('budget');
        
        if (prediction && budgetInput) {
            budgetInput.value = prediction;
            this.showToast('AI predicted budget applied!', 'success');
        }
    }

    async createSmartTrip() {
        // Enhanced trip creation with AI features
        const tripName = document.getElementById('trip-name').value.trim();
        const destination = document.getElementById('destination').value.trim();
        const startDate = document.getElementById('start-date').value;
        const endDate = document.getElementById('end-date').value;
        const travelers = document.getElementById('travelers').value;
        const budget = parseFloat(document.getElementById('budget').value);
        const tripType = document.getElementById('trip-type').value;
        const privacy = document.getElementById('privacy').value;

        // Validation
        if (!tripName || !destination || !startDate || !endDate || !travelers || !budget || !tripType) {
            this.showToast('Please fill out all required fields', 'error');
            return;
        }

        if (new Date(startDate) >= new Date(endDate)) {
            this.showToast('End date must be after start date', 'error');
            return;
        }

        // Calculate AI score for the trip
        const aiScore = await this.calculateTripAIScore(destination, tripType, budget);

        const tripData = {
            id: this.nextTripId++,
            name: tripName,
            destination: destination,
            startDate: startDate,
            endDate: endDate,
            travelers: parseInt(travelers),
            budget: budget,
            type: tripType,
            privacy: privacy,
            status: 'planned',
            spent: 0,
            itinerary: {},
            collaborators: [],
            aiScore: aiScore,
            mlOptimized: true,
            createdWithAI: true
        };

        this.trips.push(tripData);
        this.currentTrip = tripData;
        
        this.showToast('Smart trip created successfully! 🤖', 'success');
        this.openTripDetails(tripData.id);
        
        // Reset form
        document.getElementById('create-trip-form').reset();
        this.setDefaultDates();

        // Update personalization score
        this.calculatePersonalizationScore();
    }

    async calculateTripAIScore(destination, type, budget) {
        // Calculate AI optimization score based on multiple factors
        let score = 0.5; // Base score

        // Destination compatibility
        const destFeature = this.destinationFeatures.find(d => 
            d.name.toLowerCase().includes(destination.toLowerCase())
        );
        
        if (destFeature) {
            score += destFeature.mlScore * 0.4;
        }

        // Budget optimization (closer to predicted budget = higher score)
        const predictedBudget = await this.predictBudget();
        const budgetDiff = Math.abs(budget - predictedBudget) / predictedBudget;
        score += (1 - Math.min(budgetDiff, 1)) * 0.3;

        // Type compatibility with user profile
        const typeCompatibility = this.calculateTypeCompatibility(type);
        score += typeCompatibility * 0.3;

        return Math.min(Math.max(score, 0), 1);
    }

    calculateTypeCompatibility(tripType) {
        const personality = this.userProfile.travelPersonality;
        const compatibilityMatrix = {
            adventurer: { adventure: 1.0, leisure: 0.7, family: 0.6, business: 0.3, romantic: 0.5 },
            cultural: { leisure: 1.0, family: 0.8, adventure: 0.6, romantic: 0.7, business: 0.4 },
            relaxed: { leisure: 1.0, romantic: 0.9, family: 0.8, adventure: 0.3, business: 0.2 }
        };

        return compatibilityMatrix[personality]?.[tripType] || 0.5;
    }

    generateFullItinerary() {
        if (!this.currentTrip && !this.validateTripForm()) {
            this.showToast('Please fill out trip details first', 'error');
            return;
        }

        this.showToast('🤖 AI is generating your complete itinerary...', 'info');
        
        // Simulate AI processing
        setTimeout(() => {
            this.createSmartTrip();
            setTimeout(() => {
                this.generateAIItinerary();
            }, 1000);
        }, 2000);
    }

    validateTripForm() {
        const requiredFields = ['trip-name', 'destination', 'start-date', 'end-date', 'travelers', 'budget', 'trip-type'];
        return requiredFields.every(field => {
            const element = document.getElementById(field);
            return element && element.value.trim();
        });
    }

    generateAIItinerary() {
        if (!this.currentTrip) return;

        const startDate = new Date(this.currentTrip.startDate);
        const endDate = new Date(this.currentTrip.endDate);
        const daysDiff = Math.ceil((endDate - startDate) / (1000 * 60 * 60 * 24)) + 1;

        // Generate AI-powered activities for each day
        for (let day = 1; day <= daysDiff; day++) {
            const activities = this.generateDayActivities(day, daysDiff);
            this.currentTrip.itinerary[`day${day}`] = activities;
        }

        this.showToast('🎯 AI itinerary generated successfully!', 'success');
        this.renderCurrentDayActivities();
    }

    generateDayActivities(day, totalDays) {
        const activities = [];
        const destination = this.currentTrip.destination.toLowerCase();
        
        // AI logic for activity generation based on day, destination, and user preferences
        if (day === 1) {
            // Arrival day - lighter activities
            activities.push({
                time: "15:00",
                activity: "Hotel Check-in",
                location: `Central ${this.currentTrip.destination}`,
                cost: 0,
                type: "accommodation",
                notes: "AI suggested: Early check-in recommended",
                aiSuggested: true
            });
            
            activities.push({
                time: "18:00",
                activity: "Welcome Dinner",
                location: "Local Restaurant",
                cost: 45,
                type: "restaurant",
                notes: "AI recommended: Local cuisine introduction",
                aiSuggested: true
            });
        } else if (day === totalDays) {
            // Departure day - farewell activities
            activities.push({
                time: "10:00",
                activity: "Souvenir Shopping",
                location: "Local Market",
                cost: 30,
                type: "shopping",
                notes: "AI suggested: Best local crafts",
                aiSuggested: true
            });
        } else {
            // Regular days - full itinerary
            const morningActivity = this.selectActivityByTime('morning');
            const afternoonActivity = this.selectActivityByTime('afternoon');
            const eveningActivity = this.selectActivityByTime('evening');

            activities.push(morningActivity, afternoonActivity, eveningActivity);
        }

        return activities;
    }

    selectActivityByTime(timeOfDay) {
        const timeSlots = {
            morning: { start: "09:00", activities: ["Temple Visit", "Museum Tour", "Hiking Trail"] },
            afternoon: { start: "14:00", activities: ["City Tour", "Shopping", "Beach Time"] },
            evening: { start: "19:00", activities: ["Food Tour", "Cultural Show", "Sunset Viewing"] }
        };

        const slot = timeSlots[timeOfDay];
        const activity = slot.activities[Math.floor(Math.random() * slot.activities.length)];
        const cost = Math.floor(Math.random() * 100) + 10;

        return {
            time: slot.start,
            activity: activity,
            location: `${this.currentTrip.destination} - AI Selected`,
            cost: cost,
            type: "activity",
            notes: `AI optimized for ${timeOfDay}`,
            aiSuggested: true
        };
    }

    updateMLPreferences() {
        // Update ML preferences based on slider values
        const adventure = document.getElementById('adventure-slider')?.value || 0.7;
        const budget = document.getElementById('budget-slider')?.value || 0.6;
        const culture = document.getElementById('culture-slider')?.value || 0.8;

        // Update user profile
        if (this.userProfile) {
            this.userProfile.preferences.activities[0] = parseFloat(adventure); // adventure
            this.userProfile.preferences.budget = parseFloat(budget);
            this.userProfile.preferences.culture[0] = parseFloat(culture);
        }

        // Refresh recommendations
        this.generateAIRecommendations();
        this.showToast('🧠 ML preferences updated!', 'success');
    }

    refreshRecommendations() {
        this.showToast('🔄 Refreshing AI recommendations...', 'info');
        setTimeout(() => {
            this.generateAIRecommendations();
            this.showToast('✨ Recommendations updated!', 'success');
        }, 1000);
    }

    // Existing methods with AI enhancements
    updateDashboard() {
        const totalTrips = this.trips.length;
        const upcomingTrips = this.trips.filter(trip => trip.status === 'upcoming').length;
        const totalBudget = this.trips.reduce((sum, trip) => sum + trip.budget, 0);
        const aiSavings = Math.floor(totalBudget * 0.12); // Simulated AI savings

        document.getElementById('total-trips').textContent = totalTrips;
        document.getElementById('ml-accuracy').textContent = `${Math.round(this.mlAccuracy * 100)}%`;
        document.getElementById('savings-predicted').textContent = `$${aiSavings}`;

        this.renderUpcomingTrips();
        this.renderRecentActivity();
        this.renderTrendingDestinations();
        this.generateAIInsights();
    }

    renderUpcomingTrips() {
        const container = document.getElementById('ai-recommendations-list');
        if (!container) return;

        const upcomingTrips = this.trips.filter(trip => trip.status === 'upcoming');

        if (upcomingTrips.length === 0) {
            container.innerHTML = '<p>No upcoming trips. <a href="#" onclick="app.switchView(\'create-trip\')">Create your first smart trip!</a></p>';
            return;
        }

        container.innerHTML = upcomingTrips.map(trip => `
            <div class="ml-rec-item" onclick="app.openTripDetails(${trip.id})">
                <div class="rec-item-header">
                    <span class="rec-item-name">${trip.name}</span>
                    <span class="rec-confidence">${Math.round(trip.aiScore * 100)}%</span>
                </div>
                <p style="color: var(--color-text-secondary); font-size: var(--font-size-sm); margin: var(--space-4) 0 0 0;">
                    ${trip.destination} • ${this.formatDate(trip.startDate)} - ${this.formatDate(trip.endDate)}
                    ${trip.mlOptimized ? ' • 🤖 AI Optimized' : ''}
                </p>
            </div>
        `).join('');
    }

    renderRecentActivity() {
        const container = document.getElementById('recent-activity');
        if (!container) return;

        const activities = [
            { icon: '🤖', text: 'AI suggested optimal booking time for Tokyo', time: '1 hour ago' },
            { icon: '✈', text: 'Smart trip "Tokyo Adventure" created', time: '2 hours ago' },
            { icon: '🎯', text: 'ML model accuracy improved to 89%', time: '5 hours ago' },
            { icon: '💰', text: 'AI predicted $420 savings this year', time: '1 day ago' },
            { icon: '🧠', text: 'Travel personality updated: Adventurer', time: '2 days ago' }
        ];

        container.innerHTML = activities.map(activity => `
            <div class="activity-item">
                <div class="activity-icon">${activity.icon}</div>
                <div>
                    <div>${activity.text}</div>
                    <small style="color: var(--color-text-secondary)">${activity.time}</small>
                </div>
            </div>
        `).join('');
    }

    renderAnalytics() {
        this.renderAccuracyChart();
        this.renderPersonalityChart();
        this.renderPatternChart();
    }

    renderAccuracyChart() {
        const ctx = document.getElementById('accuracy-chart')?.getContext('2d');
        if (!ctx) return;

        if (window.accuracyChart) {
            window.accuracyChart.destroy();
        }

        window.accuracyChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: ['Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5', 'Week 6'],
                datasets: [{
                    label: 'ML Model Accuracy',
                    data: [0.72, 0.78, 0.81, 0.85, 0.87, 0.89],
                    borderColor: '#1FB8CD',
                    backgroundColor: 'rgba(31, 184, 205, 0.1)',
                    fill: true,
                    tension: 0.4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: {
                        display: true,
                        text: 'ML Model Learning Progress'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: false,
                        min: 0.7,
                        max: 1.0,
                        title: {
                            display: true,
                            text: 'Accuracy Score'
                        }
                    }
                }
            }
        });
    }

    renderPersonalityChart() {
        const ctx = document.getElementById('personality-chart')?.getContext('2d');
        if (!ctx) return;

        if (window.personalityChart) {
            window.personalityChart.destroy();
        }

        window.personalityChart = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Adventure', 'Culture', 'Relaxation', 'Food', 'Nature', 'Urban'],
                datasets: [{
                    label: 'Your Preferences',
                    data: [0.9, 0.8, 0.4, 0.7, 0.6, 0.5],
                    borderColor: '#1FB8CD',
                    backgroundColor: 'rgba(31, 184, 205, 0.2)',
                    pointBackgroundColor: '#1FB8CD'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: {
                        display: true,
                        text: 'AI-Learned Travel Personality'
                    }
                },
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1.0
                    }
                }
            }
        });
    }

    renderPatternChart() {
        const ctx = document.getElementById('pattern-chart')?.getContext('2d');
        if (!ctx) return;

        if (window.patternChart) {
            window.patternChart.destroy();
        }

        window.patternChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Adventure', 'Cultural', 'Leisure', 'Business', 'Family'],
                datasets: [{
                    data: [40, 30, 20, 5, 5],
                    backgroundColor: ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F']
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: {
                        display: true,
                        text: 'Trip Type Distribution'
                    },
                    legend: {
                        position: 'bottom'
                    }
                }
            }
        });
    }

    renderProfile() {
        // Update travel personality
        const personalityEl = document.getElementById('travel-personality');
        if (personalityEl) {
            personalityEl.textContent = this.userProfile.travelPersonality.charAt(0).toUpperCase() + 
                                       this.userProfile.travelPersonality.slice(1);
        }

        // Render preference radar chart
        this.renderPreferenceRadar();
    }

    renderPreferenceRadar() {
        const ctx = document.getElementById('preference-radar')?.getContext('2d');
        if (!ctx) return;

        if (window.preferenceRadar) {
            window.preferenceRadar.destroy();
        }

        window.preferenceRadar = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Adventure', 'Culture', 'Budget Conscious', 'Nature', 'Urban', 'Social'],
                datasets: [{
                    label: 'Current Preferences',
                    data: [0.9, 0.8, 0.6, 0.7, 0.5, 0.6],
                    borderColor: '#1FB8CD',
                    backgroundColor: 'rgba(31, 184, 205, 0.2)',
                    pointBackgroundColor: '#1FB8CD'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: {
                        display: true,
                        text: 'ML-Learned Preferences'
                    }
                },
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1.0
                    }
                }
            }
        });
    }

    // Enhanced existing methods
    openTripDetails(tripId) {
        const trip = this.trips.find(t => t.id === tripId);
        if (!trip) return;

        this.currentTrip = trip;
        this.currentDay = 1;

        // Update trip header with AI score
        document.getElementById('current-trip-name').textContent = trip.name;
        document.getElementById('current-trip-details').textContent = 
            `${trip.destination} • ${this.formatDate(trip.startDate)} - ${this.formatDate(trip.endDate)}`;
        
        const aiScoreEl = document.getElementById('trip-ai-score');
        if (aiScoreEl) {
            aiScoreEl.textContent = `${Math.round(trip.aiScore * 100)}%`;
        }

        this.generateDaysList();
        this.switchView('trip-details');
        this.switchTripTab('itinerary');
        this.generateTripRecommendations();
    }

    generateTripRecommendations() {
        if (!this.currentTrip) return;

        const recommendations = [
            {
                type: 'optimization',
                title: '⚡ Route Optimization',
                description: 'AI suggests reordering Day 2 activities to save 45 minutes travel time',
                action: 'Optimize Route'
            },
            {
                type: 'activity',
                title: '🎭 Cultural Experience',
                description: 'Based on your interests, consider adding a traditional tea ceremony',
                action: 'Add Activity'
            },
            {
                type: 'budget',
                title: '💰 Budget Alert',
                description: 'You\'re 15% under budget. ML suggests upgrading accommodation',
                action: 'View Options'
            },
            {
                type: 'weather',
                title: '🌦️ Weather Advisory',
                description: 'Rain predicted for Day 3. AI recommends indoor alternatives',
                action: 'See Alternatives'
            }
        ];

        const container = document.getElementById('trip-recommendations');
        if (container) {
            container.innerHTML = recommendations.map(rec => `
                <div class="live-rec-item">
                    <div class="live-rec-header">
                        <span class="live-rec-title">${rec.title}</span>
                        <span class="confidence-score">AI</span>
                    </div>
                    <p style="margin: var(--space-8) 0; color: var(--color-text-secondary);">
                        ${rec.description}
                    </p>
                    <div class="live-rec-actions">
                        <button class="btn btn--outline btn--sm" onclick="app.applyRecommendation('${rec.type}')">
                            ${rec.action}
                        </button>
                        <button class="btn btn--outline btn--sm" onclick="app.dismissRecommendation(this)">
                            Dismiss
                        </button>
                    </div>
                </div>
            `).join('');
        }
    }

    applyRecommendation(type) {
        this.showToast(`🤖 Applying ${type} recommendation...`, 'info');
        setTimeout(() => {
            this.showToast('✨ Recommendation applied successfully!', 'success');
        }, 1500);
    }

    dismissRecommendation(button) {
        const recItem = button.closest('.live-rec-item');
        if (recItem) {
            recItem.style.opacity = '0.5';
            recItem.style.pointerEvents = 'none';
        }
        this.showToast('Recommendation dismissed', 'info');
    }

    optimizeTrip() {
        if (!this.currentTrip) return;

        this.showToast('🧠 AI is optimizing your trip...', 'info');
        
        setTimeout(() => {
            // Simulate AI optimization
            this.currentTrip.aiScore = Math.min(this.currentTrip.aiScore + 0.05, 1.0);
            this.currentTrip.mlOptimized = true;
            
            const aiScoreEl = document.getElementById('trip-ai-score');
            if (aiScoreEl) {
                aiScoreEl.textContent = `${Math.round(this.currentTrip.aiScore * 100)}%`;
            }
            
            this.showToast('🎯 Trip optimized! AI score improved by 5%', 'success');
            this.generateTripRecommendations();
        }, 2000);
    }

    suggestActivities() {
        const suggestions = [
            'Temple Visit', 'Food Tour', 'Museum Experience', 
            'Local Market', 'Cultural Show', 'Nature Walk'
        ];
        
        const container = document.getElementById('suggested-activities');
        if (container) {
            container.innerHTML = suggestions.map(activity => 
                `<button class="suggestion-chip" onclick="app.applySuggestion('${activity}')">${activity}</button>`
            ).join('');
        }
        
        this.openActivityModal();
    }

    applySuggestion(suggestion) {
        const nameInput = document.getElementById('activity-name');
        if (nameInput) {
            nameInput.value = suggestion;
        }
        
        // Add predicted cost
        const costInput = document.getElementById('activity-cost');
        const predictedCost = Math.floor(Math.random() * 80) + 20;
        if (costInput) {
            costInput.placeholder = predictedCost.toString();
        }
        
        const predictionEl = document.getElementById('predicted-cost');
        if (predictionEl) {
            predictionEl.textContent = predictedCost;
        }
        
        this.showToast(`✨ Applied suggestion: ${suggestion}`, 'success');
    }

    optimizeItinerary() {
        if (!this.currentTrip) return;

        this.showToast('🧠 AI is optimizing your itinerary...', 'info');
        
        setTimeout(() => {
            // Simulate itinerary optimization
            Object.keys(this.currentTrip.itinerary).forEach(dayKey => {
                const activities = this.currentTrip.itinerary[dayKey];
                // Sort activities by time for better flow
                activities.sort((a, b) => a.time.localeCompare(b.time));
                
                // Mark as AI optimized
                activities.forEach(activity => {
                    if (!activity.aiSuggested) {
                        activity.notes = (activity.notes || '') + ' [AI Optimized]';
                    }
                });
            });
            
            this.renderCurrentDayActivities();
            this.showToast('🎯 Itinerary optimized for better flow and timing!', 'success');
        }, 2000);
    }

    resetMLPreferences() {
        // Reset to default preferences
        ['adventure', 'budget', 'culture'].forEach(pref => {
            const slider = document.getElementById(`${pref}-slider`);
            const value = document.getElementById(`${pref}-value`);
            if (slider && value) {
                slider.value = 0.5;
                value.textContent = '0.5';
            }
        });
        
        this.updateMLPreferences();
        this.showToast('🔄 ML preferences reset to defaults', 'info');
    }

    exportMLData() {
        const data = {
            userProfile: this.userProfile,
            trips: this.trips,
            mlAccuracy: this.mlAccuracy,
            personalizationScore: this.personalizationScore,
            exportDate: new Date().toISOString()
        };
        
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ai-travel-data.json';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        
        this.showToast('📊 ML data exported successfully!', 'success');
    }

    // Existing methods remain the same but enhanced where needed
    generateDaysList() {
        if (!this.currentTrip) return;

        const startDate = new Date(this.currentTrip.startDate);
        const endDate = new Date(this.currentTrip.endDate);
        const daysDiff = Math.ceil((endDate - startDate) / (1000 * 60 * 60 * 24)) + 1;

        const daysContainer = document.getElementById('days-list');
        if (!daysContainer) return;
        
        daysContainer.innerHTML = '';

        for (let i = 1; i <= daysDiff; i++) {
            const dayButton = document.createElement('button');
            dayButton.className = `day-button ${i === this.currentDay ? 'active' : ''}`;
            dayButton.textContent = `Day ${i}`;
            dayButton.onclick = () => this.switchDay(i);
            daysContainer.appendChild(dayButton);
        }

        this.renderCurrentDayActivities();
    }

    switchDay(day) {
        this.currentDay = day;
        
        document.querySelectorAll('.day-button').forEach(btn => btn.classList.remove('active'));
        document.querySelectorAll('.day-button')[day - 1]?.classList.add('active');
        
        document.getElementById('current-day').textContent = `Day ${day}`;
        this.renderCurrentDayActivities();
    }

    renderCurrentDayActivities() {
        if (!this.currentTrip) return;

        const dayKey = `day${this.currentDay}`;
        const activities = this.currentTrip.itinerary[dayKey] || [];
        const container = document.getElementById('activities-list');
        if (!container) return;

        if (activities.length === 0) {
            container.innerHTML = '<p style="color: var(--color-text-secondary); text-align: center; padding: var(--space-24);">No activities planned for this day. Click "✨ AI Suggest" or "Add Activity" to get started!</p>';
            return;
        }

        container.innerHTML = activities.map((activity, index) => `
            <div class="activity-item-detail ${activity.aiSuggested ? 'ai-suggested' : ''}" draggable="true" data-index="${index}">
                <div class="activity-header">
                    <span class="activity-time">${activity.time}</span>
                    <div>
                        <span class="activity-cost">$${activity.cost}</span>
                        ${activity.aiSuggested ? '<span style="margin-left: 8px; font-size: 12px;">🤖</span>' : ''}
                    </div>
                </div>
                <div class="activity-name">${activity.activity}</div>
                <div class="activity-location">📍 ${activity.location}</div>
                <span class="activity-type-badge">${activity.type}</span>
                ${activity.notes ? `<div class="activity-notes">${activity.notes}</div>` : ''}
            </div>
        `).join('');
    }

    switchTripTab(tabName) {
        document.querySelectorAll('.trip-tab').forEach(tab => tab.classList.remove('active'));
        document.querySelector(`[data-tab="${tabName}"]`)?.classList.add('active');

        document.querySelectorAll('.trip-tab-content').forEach(content => content.classList.remove('active'));
        document.getElementById(`${tabName}-tab`)?.classList.add('active');

        if (tabName === 'budget') {
            this.renderBudgetOverview();
        } else if (tabName === 'collaborators') {
            this.renderCollaborators();
        } else if (tabName === 'recommendations') {
            this.generateTripRecommendations();
        }
    }

    renderBudgetOverview() {
        if (!this.currentTrip) return;

        const remaining = this.currentTrip.budget - this.currentTrip.spent;
        const predicted = Math.round(this.currentTrip.budget * 1.1); // AI prediction

        document.getElementById('trip-total-budget').textContent = `$${this.currentTrip.budget.toLocaleString()}`;
        document.getElementById('trip-total-spent').textContent = `$${this.currentTrip.spent.toLocaleString()}`;
        document.getElementById('trip-predicted').textContent = `$${predicted.toLocaleString()}`;

        this.createBudgetChart();
    }

    createBudgetChart() {
        const ctx = document.getElementById('budget-chart')?.getContext('2d');
        if (!ctx) return;
        
        const categorySpending = this.calculateCategorySpending();
        
        if (window.budgetChart) {
            window.budgetChart.destroy();
        }
        
        window.budgetChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: categorySpending.labels,
                datasets: [{
                    data: categorySpending.values,
                    backgroundColor: ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F', '#DB4545']
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom'
                    },
                    title: {
                        display: true,
                        text: 'AI-Enhanced Budget Analysis'
                    }
                }
            }
        });
    }

    calculateCategorySpending() {
        if (!this.currentTrip?.itinerary) {
            return { labels: ['No data'], values: [1] };
        }

        const categoryTotals = {};
        
        Object.values(this.currentTrip.itinerary).forEach(dayActivities => {
            dayActivities.forEach(activity => {
                const category = activity.type;
                categoryTotals[category] = (categoryTotals[category] || 0) + activity.cost;
            });
        });

        const labels = Object.keys(categoryTotals);
        const values = Object.values(categoryTotals);

        if (labels.length === 0) {
            return { labels: ['No expenses yet'], values: [1] };
        }

        return { labels, values };
    }

    renderCollaborators() {
        if (!this.currentTrip) return;

        const container = document.getElementById('collaborators-list');
        if (!container) return;
        
        const collaborators = this.currentTrip.collaborators || [];

        if (collaborators.length === 0) {
            container.innerHTML = '<p style="color: var(--color-text-secondary);">No collaborators yet. Invite friends to help plan this trip!</p>';
            return;
        }

        container.innerHTML = collaborators.map(email => `
            <div class="collaborator-item">
                <div class="collaborator-avatar">${email.charAt(0).toUpperCase()}</div>
                <div>
                    <div>${email}</div>
                    <small style="color: var(--color-text-secondary);">Collaborator</small>
                </div>
            </div>
        `).join('');
    }

    openActivityModal() {
        document.getElementById('add-activity-modal')?.classList.remove('hidden');
        
        // Generate AI activity suggestions
        this.generateActivitySuggestions();
    }

    generateActivitySuggestions() {
        const suggestions = this.activityRecommendations
            .sort((a, b) => b.confidence - a.confidence)
            .slice(0, 4)
            .map(rec => rec.activity);
        
        const container = document.getElementById('suggested-activities');
        if (container) {
            container.innerHTML = suggestions.map(activity => 
                `<button class="suggestion-chip" onclick="app.applySuggestion('${activity}')">${activity}</button>`
            ).join('');
        }
    }

    closeActivityModal() {
        document.getElementById('add-activity-modal')?.classList.add('hidden');
        document.getElementById('add-activity-form')?.reset();
    }

    addActivity() {
        if (!this.currentTrip) return;

        const activity = {
            time: document.getElementById('activity-time')?.value,
            activity: document.getElementById('activity-name')?.value,
            location: document.getElementById('activity-location')?.value,
            cost: parseFloat(document.getElementById('activity-cost')?.value) || 0,
            type: document.getElementById('activity-type')?.value,
            notes: document.getElementById('activity-notes')?.value,
            aiSuggested: false
        };

        if (!activity.time || !activity.activity || !activity.type) {
            this.showToast('Please fill out required fields', 'error');
            return;
        }

        const dayKey = `day${this.currentDay}`;
        if (!this.currentTrip.itinerary[dayKey]) {
            this.currentTrip.itinerary[dayKey] = [];
        }

        this.currentTrip.itinerary[dayKey].push(activity);
        this.currentTrip.spent += activity.cost;

        // Sort activities by time
        this.currentTrip.itinerary[dayKey].sort((a, b) => a.time.localeCompare(b.time));

        this.renderCurrentDayActivities();
        this.closeActivityModal();
        this.showToast('Activity added successfully! 🎯', 'success');
    }

    inviteCollaborator() {
        const email = document.getElementById('invite-email')?.value.trim();
        if (!email || !this.isValidEmail(email)) {
            this.showToast('Please enter a valid email address', 'error');
            return;
        }

        if (!this.currentTrip) return;

        if (this.currentTrip.collaborators.includes(email)) {
            this.showToast('This person is already a collaborator', 'warning');
            return;
        }

        this.currentTrip.collaborators.push(email);
        document.getElementById('invite-email').value = '';
        this.renderCollaborators();
        this.showToast(`🤖 AI-powered invitation sent to ${email}`, 'success');
    }

    renderTripsGrid() {
        const container = document.getElementById('trips-grid');
        if (!container) return;
        
        const trips = this.getFilteredTrips();

        if (trips.length === 0) {
            container.innerHTML = '<p style="text-align: center; color: var(--color-text-secondary); grid-column: 1/-1;">No trips found. Create your first smart trip to get started!</p>';
            return;
        }

        container.innerHTML = trips.map(trip => `
            <div class="trip-card-large ${trip.mlOptimized ? 'ai-optimized' : ''}" onclick="app.openTripDetails(${trip.id})">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: var(--space-8);">
                    <h3 style="margin: 0;">${trip.name}</h3>
                    ${trip.mlOptimized ? '<span style="font-size: 20px;">🤖</span>' : ''}
                </div>
                <p>📍 ${trip.destination}</p>
                <p>📅 ${this.formatDate(trip.startDate)} - ${this.formatDate(trip.endDate)}</p>
                <p>👥 ${trip.travelers} traveler${trip.travelers > 1 ? 's' : ''}</p>
                <div class="trip-meta">
                    <div>
                        <span class="trip-status ${trip.status}">${trip.status}</span>
                        ${trip.aiScore ? `<span class="ai-score-badge" style="margin-left: var(--space-8);">AI: ${Math.round(trip.aiScore * 100)}%</span>` : ''}
                    </div>
                    <span class="trip-budget">$${trip.budget.toLocaleString()}</span>
                </div>
            </div>
        `).join('');
    }

    getFilteredTrips() {
        let filtered = [...this.trips];

        const searchTerm = document.getElementById('trips-search')?.value.toLowerCase();
        if (searchTerm) {
            filtered = filtered.filter(trip => 
                trip.name.toLowerCase().includes(searchTerm) ||
                trip.destination.toLowerCase().includes(searchTerm)
            );
        }

        const statusFilter = document.getElementById('status-filter')?.value;
        if (statusFilter) {
            filtered = filtered.filter(trip => trip.status === statusFilter);
        }

        return filtered;
    }

    filterTrips() {
        this.renderTripsGrid();
    }

    sortTrips() {
        const sortBy = document.getElementById('sort-filter')?.value;
        
        this.trips.sort((a, b) => {
            switch (sortBy) {
                case 'ai-score':
                    return (b.aiScore || 0) - (a.aiScore || 0);
                case 'name':
                    return a.name.localeCompare(b.name);
                case 'budget':
                    return b.budget - a.budget;
                case 'date':
                default:
                    return new Date(a.startDate) - new Date(b.startDate);
            }
        });

        this.renderTripsGrid();
    }

    renderDestinations() {
        const container = document.getElementById('destinations-grid');
        if (!container) return;
        
        container.innerHTML = this.popularDestinations.map(destination => `
            <div class="destination-card ${destination.aiRecommended ? 'ai-recommended' : ''}" onclick="app.selectDestination('${destination.name}')">
                <img src="${destination.image}" alt="${destination.name}" class="destination-image">
                <div class="destination-info">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                        <h3 style="margin: 0 0 var(--space-8) 0;">${destination.name}</h3>
                        ${destination.aiRecommended ? '<span style="font-size: 16px;">🤖</span>' : ''}
                    </div>
                    <div class="destination-meta">
                        <span class="destination-rating">⭐ ${destination.rating}</span>
                        <span class="destination-budget">${destination.avgBudget}</span>
                    </div>
                    ${destination.mlScore ? `
                        <div style="margin-top: var(--space-8);">
                            <small style="color: var(--color-success);">ML Score: ${Math.round(destination.mlScore * 100)}%</small>
                        </div>
                    ` : ''}
                </div>
            </div>
        `).join('');
    }

    selectDestination(destinationName) {
        this.switchView('create-trip');
        const destInput = document.getElementById('destination');
        if (destInput) {
            destInput.value = destinationName;
        }
        this.generateTripSuggestions();
        this.showToast(`✨ ${destinationName} selected with AI insights!`, 'success');
    }

    // Utility functions
    formatDate(dateString) {
        const date = new Date(dateString);
        return date.toLocaleDateString('en-US', { 
            month: 'short', 
            day: 'numeric' 
        });
    }

    isValidEmail(email) {
        const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        return emailRegex.test(email);
    }

    showToast(message, type = 'info') {
        const toastContainer = document.getElementById('toast-container');
        if (!toastContainer) return;
        
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;

        toastContainer.appendChild(toast);

        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 3000);
    }
}

// Initialize the AI-powered app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.app = new AITripPlannerApp();
});