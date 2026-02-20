# Project Structure
ai_vision_processor/
├── src/ai_vision_processor/          # Main package
│   ├── init.py                   # Package exports
│   ├── cli.py                        # Command-line interface
│   ├── core/                         # Core processing modules
│   │   ├── init.py
│   │   ├── engine.py                 # Main orchestrator
│   │   ├── models.py                 # Data models (Pydantic/dataclasses)
│   │   ├── parser.py                 # Metadata extraction
│   │   ├── processors.py             # File format handlers
│   │   └── providers.py              # AI model abstractions
│   ├── api/                          # Web API
│   │   ├── init.py
│   │   └── server.py                 # FastAPI application
│   ├── storage/                      # Persistence layer
│   │   ├── init.py
│   │   ├── metadata_store.py         # SQLite storage
│   │   └── file_store.py             # Physical file storage
│   ├── workflow/                     # Automation
│   │   ├── init.py
│   │   └── automation.py             # Post-processing workflows
│   └── utils/                        # Utilities
│       ├── init.py
│       ├── config.py                 # Configuration management
│       └── logging_config.py         # Logging setup
├── tests/                            # Test suite
│   ├── init.py
│   ├── unit/                         # Unit tests
│   │   ├── test_parser.py
│   │   └── test_processors.py
│   └── integration/                  # Integration tests
├── scripts/                          # Setup scripts
│   ├── setup.sh                      # Linux/Mac setup
│   ├── setup.ps1                     # Windows setup
│   ├── run.sh                        # Run server
│   └── validate_setup.py             # Setup validator
├── config/                           # Configuration files
├── docs/                             # Documentation
├── storage/                          # Default file storage (gitignored)
├── data/                             # Default database location (gitignored)
├── .env.example                      # Environment template
├── .gitignore                        # Git ignore rules
├── Dockerfile                        # Container build
├── docker-compose.yml                # Container orchestration
├── Makefile                          # Build automation
├── pyproject.toml                    # Modern Python packaging
├── setup.py                          # Package setup
├── requirements.txt                  # Dependencies
├── README.md                         # Main documentation
└── PROJECT_STRUCTURE.md              # This file

## Module Responsibilities

### Core Modules

| Module | Responsibility | Key Classes |
|--------|---------------|-------------|
| `engine.py` | Orchestration | `DocumentProcessingEngine` |
| `providers.py` | AI model abstraction | `VisionProvider`, `QwenVLProvider`, `OpenAIGPT4VProvider` |
| `processors.py` | File conversion | `ImageProcessor`, `PDFProcessor` |
| `parser.py` | Text analysis | `MetadataParser` |
| `models.py` | Data structures | `ProcessingResult`, `ExtractedMetadata` |

### Storage Modules

| Module | Responsibility | Key Classes |
|--------|---------------|-------------|
| `metadata_store.py` | Database | `SQLiteMetadataStore`, `InMemoryMetadataStore` |
| `file_store.py` | File organization | `FileStorage` |

### API & Workflow

| Module | Responsibility | Key Classes |
|--------|---------------|-------------|
| `server.py` | REST API | `APIServer`, `create_app` |
| `automation.py` | Post-processing | `WorkflowEngine`, `ElasticsearchIndexer` |

## Data Flow

    Input (File Upload/CLI)
    ↓
    DocumentProcessor (Convert to images)
    ↓
    VisionProvider (AI analysis)
    ↓
    MetadataParser (Extract structure)
    ↓
    FileStorage (Save organized)
    ↓
    MetadataStore (Persist metadata)
    ↓
    WorkflowEngine (Optional post-processing)
    ↓
    Response (JSON metadata)

plain
Copy

