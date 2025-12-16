//! SFHM CLI - Salience-First Hierarchical Memory
//!
//! A command-line interface for managing hierarchical memory
//! for LLM context compression.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sfhm_core::{MemoryConfig, MemoryManager, Role, Turn};
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

#[derive(Parser)]
#[command(name = "sfhm")]
#[command(author, version, about = "Salience-First Hierarchical Memory for LLM context compression")]
struct Cli {
    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    /// Context window size
    #[arg(short, long, default_value = "128000")]
    context_window: usize,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start an interactive session
    Interactive {
        /// Initial goal
        #[arg(short, long)]
        goal: String,

        /// Constraints (can be repeated)
        #[arg(short, long)]
        constraint: Vec<String>,
    },

    /// Process a conversation file
    Process {
        /// Input file (JSON array of turns)
        #[arg(short, long)]
        input: PathBuf,

        /// Output file for compressed context
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Goal for the task
        #[arg(short, long)]
        goal: String,

        /// Constraints
        #[arg(short, long)]
        constraint: Vec<String>,
    },

    /// Show memory statistics
    Stats {
        /// Memory state file
        #[arg(short, long)]
        state: PathBuf,
    },

    /// Compress a memory state
    Compress {
        /// Memory state file
        #[arg(short, long)]
        state: PathBuf,

        /// Target utilization (0.0 to 1.0)
        #[arg(short, long, default_value = "0.7")]
        target: f64,
    },

    /// Demo mode - show SFHM in action
    Demo,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Setup logging
    let log_level = if cli.verbose { Level::DEBUG } else { Level::INFO };
    let subscriber = FmtSubscriber::builder()
        .with_max_level(log_level)
        .with_target(false)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let config = MemoryConfig {
        context_window: cli.context_window,
        ..Default::default()
    };

    match cli.command {
        Commands::Interactive { goal, constraint } => {
            run_interactive(config, &goal, constraint).await?;
        }
        Commands::Process {
            input,
            output,
            goal,
            constraint,
        } => {
            run_process(config, input, output, &goal, constraint).await?;
        }
        Commands::Stats { state } => {
            show_stats(state)?;
        }
        Commands::Compress { state, target } => {
            run_compress(state, target)?;
        }
        Commands::Demo => {
            run_demo(config).await?;
        }
    }

    Ok(())
}

async fn run_interactive(config: MemoryConfig, goal: &str, constraints: Vec<String>) -> Result<()> {
    let mut manager = MemoryManager::new(config);
    manager.initialize(goal, constraints);

    println!("SFHM Interactive Mode");
    println!("====================");
    println!("Goal: {}", goal);
    println!();
    println!("Commands:");
    println!("  /context - Show current context");
    println!("  /stats   - Show memory statistics");
    println!("  /compress - Force compression");
    println!("  /reset   - Reset memory");
    println!("  /quit    - Exit");
    println!();

    let stdin = io::stdin();
    let mut turn_id = 0u64;

    loop {
        print!("You> ");
        io::stdout().flush()?;

        let mut input = String::new();
        stdin.lock().read_line(&mut input)?;
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        match input {
            "/quit" | "/exit" | "/q" => {
                println!("Goodbye!");
                break;
            }
            "/context" => {
                println!("\n{}\n", manager.build_context(None)?);
            }
            "/stats" => {
                let stats = manager.get_stats();
                println!("\nMemory Statistics:");
                println!("  Total tokens: {}", stats.total_tokens);
                println!("  Utilization: {:.1}%", stats.utilization * 100.0);
                println!("  Compressions: {}", stats.compression_count);
                println!("\nLayer Usage:");
                for (name, layer_stats) in &stats.layer_stats {
                    println!(
                        "  {}: {} tokens ({:.1}%)",
                        name,
                        layer_stats.tokens,
                        layer_stats.utilization * 100.0
                    );
                }
                println!();
            }
            "/compress" => {
                let freed = manager.compress(None);
                println!("Compressed: freed {} tokens\n", freed);
            }
            "/reset" => {
                manager.reset();
                println!("Memory reset.\n");
            }
            _ => {
                // Treat as user input
                turn_id += 1;
                manager.ingest_turn(Turn {
                    id: turn_id,
                    role: Role::User,
                    content: input.to_string(),
                    ..Default::default()
                });

                // Simulate assistant response
                turn_id += 1;
                let response = format!("[Assistant would respond to: {}]", input);
                manager.ingest_turn(Turn {
                    id: turn_id,
                    role: Role::Assistant,
                    content: response.clone(),
                    ..Default::default()
                });

                println!("Assistant> {}\n", response);

                // Show utilization
                let stats = manager.get_stats();
                println!(
                    "[Memory: {} tokens, {:.1}% utilization]\n",
                    stats.total_tokens,
                    stats.utilization * 100.0
                );
            }
        }
    }

    Ok(())
}

async fn run_process(
    config: MemoryConfig,
    input: PathBuf,
    output: Option<PathBuf>,
    goal: &str,
    constraints: Vec<String>,
) -> Result<()> {
    info!("Processing conversation from {:?}", input);

    let mut manager = MemoryManager::new(config);
    manager.initialize(goal, constraints);

    // Read input file
    let content = std::fs::read_to_string(&input)
        .with_context(|| format!("Failed to read input file: {:?}", input))?;

    let turns: Vec<Turn> = serde_json::from_str(&content)
        .with_context(|| "Failed to parse input as JSON array of turns")?;

    info!("Processing {} turns", turns.len());

    // Ingest all turns
    for turn in turns {
        manager.ingest_turn(turn);
    }

    // Extract salience
    let extracted = manager.extract_salience().await?;
    info!("Extracted {} salient items", extracted);

    // Build context
    let context = manager.build_context(None)?;

    // Output
    if let Some(output_path) = output {
        std::fs::write(&output_path, &context)
            .with_context(|| format!("Failed to write output file: {:?}", output_path))?;
        info!("Context written to {:?}", output_path);
    } else {
        println!("{}", context);
    }

    // Show stats
    let stats = manager.get_stats();
    info!(
        "Final: {} tokens, {:.1}% utilization",
        stats.total_tokens,
        stats.utilization * 100.0
    );

    Ok(())
}

fn show_stats(state_path: PathBuf) -> Result<()> {
    let content = std::fs::read_to_string(&state_path)
        .with_context(|| format!("Failed to read state file: {:?}", state_path))?;

    let state: serde_json::Value = serde_json::from_str(&content)?;

    println!("SFHM Memory State");
    println!("=================");
    println!("{}", serde_json::to_string_pretty(&state)?);

    Ok(())
}

fn run_compress(state_path: PathBuf, target: f64) -> Result<()> {
    info!("Compressing state from {:?} to {:.0}%", state_path, target * 100.0);

    // For now, just show what would happen
    println!("Compression would target {:.0}% utilization", target * 100.0);
    println!("State file: {:?}", state_path);

    Ok(())
}

async fn run_demo(config: MemoryConfig) -> Result<()> {
    println!("SFHM Demo - Salience-First Hierarchical Memory");
    println!("==============================================\n");

    let mut manager = MemoryManager::new(config);

    // Initialize
    println!("1. Initializing with goal and constraints...\n");
    manager.initialize(
        "Build a REST API for user authentication",
        vec![
            "Must use Rust".to_string(),
            "Must use JWT tokens".to_string(),
            "Must support OAuth2".to_string(),
        ],
    );

    // Show initial state
    println!("Initial Memory State:");
    let stats = manager.get_stats();
    println!("  Total tokens: {}", stats.total_tokens);
    println!("  Utilization: {:.2}%\n", stats.utilization * 100.0);

    // Simulate conversation
    println!("2. Simulating conversation turns...\n");

    let turns = vec![
        ("user", "I need help creating an authentication API with login and logout endpoints."),
        ("assistant", "I'll create a REST API using Actix-web with JWT authentication. Let me set up the project structure first."),
        ("user", "Great, what dependencies do we need?"),
        ("assistant", "We'll need actix-web for the server, jsonwebtoken for JWT handling, and argon2 for password hashing. I've decided to use the latest versions."),
        ("user", "Can you show me the user model?"),
        ("assistant", "Here's the User struct:\n\nstruct User {\n    id: Uuid,\n    email: String,\n    password_hash: String,\n}\n\nThis will be stored in our database."),
    ];

    for (i, (role, content)) in turns.iter().enumerate() {
        manager.ingest_turn(Turn {
            id: i as u64,
            role: if *role == "user" { Role::User } else { Role::Assistant },
            content: content.to_string(),
            ..Default::default()
        });
        println!("  Turn {}: [{}] {}...", i, role, &content[..content.len().min(50)]);
    }

    println!();

    // Extract salience
    println!("3. Extracting salient information...\n");
    let extracted = manager.extract_salience().await?;
    println!("  Extracted {} salient items\n", extracted);

    // Show final context
    println!("4. Building compressed context...\n");
    let context = manager.build_context(None)?;
    println!("{}\n", context);

    // Final stats
    println!("5. Final Statistics:");
    let stats = manager.get_stats();
    println!("  Total tokens: {}", stats.total_tokens);
    println!("  Utilization: {:.2}%", stats.utilization * 100.0);
    println!("  Compressions: {}", stats.compression_count);
    println!("  Salience extractions: {}", stats.salience_extractions);

    println!("\nLayer Breakdown:");
    for (name, layer_stats) in &stats.layer_stats {
        println!(
            "  {}: {} tokens, {} items ({:.1}%)",
            name,
            layer_stats.tokens,
            layer_stats.items,
            layer_stats.utilization * 100.0
        );
    }

    Ok(())
}
