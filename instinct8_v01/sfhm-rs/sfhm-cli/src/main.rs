//! SFHM CLI - Salience-First Hierarchical Memory
//!
//! A command-line interface for managing hierarchical memory
//! for LLM context compression.

use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use sfhm_core::{MemoryConfig, MemoryManager, MemoryStats, Role, Turn};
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
    /// JSON RPC mode - read commands from stdin, write results to stdout
    Json,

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

    /// Demo mode - show SFHM in action
    Demo,
}

// JSON RPC types
#[derive(Debug, Deserialize)]
#[serde(tag = "method")]
enum JsonRequest {
    #[serde(rename = "initialize")]
    Initialize { goal: String, constraints: Vec<String> },

    #[serde(rename = "ingest_turn")]
    IngestTurn { turn: JsonTurn },

    #[serde(rename = "ingest_turns")]
    IngestTurns { turns: Vec<JsonTurn> },

    #[serde(rename = "compress")]
    Compress { target: Option<f64> },

    #[serde(rename = "build_context")]
    BuildContext { query: Option<String> },

    #[serde(rename = "get_stats")]
    GetStats,

    #[serde(rename = "reset")]
    Reset,

    #[serde(rename = "quit")]
    Quit,
}

#[derive(Debug, Deserialize)]
struct JsonTurn {
    id: Option<u64>,
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct JsonResponse {
    success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl JsonResponse {
    fn ok(result: serde_json::Value) -> Self {
        Self { success: true, result: Some(result), error: None }
    }

    fn ok_empty() -> Self {
        Self { success: true, result: None, error: None }
    }

    fn err(msg: &str) -> Self {
        Self { success: false, result: None, error: Some(msg.to_string()) }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let config = MemoryConfig {
        context_window: cli.context_window,
        auto_compress: false,
        ..Default::default()
    };

    match cli.command {
        Commands::Json => {
            run_json_mode(config)?;
        }
        Commands::Interactive { goal, constraint } => {
            // Setup logging for interactive mode
            let log_level = if cli.verbose { Level::DEBUG } else { Level::INFO };
            let subscriber = FmtSubscriber::builder()
                .with_max_level(log_level)
                .with_target(false)
                .finish();
            let _ = tracing::subscriber::set_global_default(subscriber);

            run_interactive(config, &goal, constraint).await?;
        }
        Commands::Process {
            input,
            output,
            goal,
            constraint,
        } => {
            // Setup logging
            let log_level = if cli.verbose { Level::DEBUG } else { Level::INFO };
            let subscriber = FmtSubscriber::builder()
                .with_max_level(log_level)
                .with_target(false)
                .finish();
            let _ = tracing::subscriber::set_global_default(subscriber);

            run_process(config, input, output, &goal, constraint).await?;
        }
        Commands::Demo => {
            run_demo(config).await?;
        }
    }

    Ok(())
}

/// JSON RPC mode - reads JSON commands from stdin, writes JSON responses to stdout
fn run_json_mode(config: MemoryConfig) -> Result<()> {
    let mut manager = MemoryManager::new(config);
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    // Read each line as a JSON command
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<JsonRequest>(&line) {
            Ok(request) => handle_json_request(&mut manager, request),
            Err(e) => JsonResponse::err(&format!("Invalid JSON: {}", e)),
        };

        // Check if we should quit
        let should_quit = matches!(
            serde_json::from_str::<JsonRequest>(&line),
            Ok(JsonRequest::Quit)
        );

        // Write response
        serde_json::to_writer(&mut stdout, &response)?;
        writeln!(stdout)?;
        stdout.flush()?;

        if should_quit {
            break;
        }
    }

    Ok(())
}

fn handle_json_request(manager: &mut MemoryManager, request: JsonRequest) -> JsonResponse {
    match request {
        JsonRequest::Initialize { goal, constraints } => {
            manager.initialize(&goal, constraints);
            JsonResponse::ok_empty()
        }

        JsonRequest::IngestTurn { turn } => {
            let rust_turn = Turn {
                id: turn.id.unwrap_or(0),
                role: match turn.role.as_str() {
                    "assistant" => Role::Assistant,
                    "system" => Role::System,
                    "tool" => Role::Tool,
                    _ => Role::User,
                },
                content: turn.content,
                ..Default::default()
            };
            manager.ingest_turn(rust_turn);
            JsonResponse::ok_empty()
        }

        JsonRequest::IngestTurns { turns } => {
            for turn in turns {
                let rust_turn = Turn {
                    id: turn.id.unwrap_or(0),
                    role: match turn.role.as_str() {
                        "assistant" => Role::Assistant,
                        "system" => Role::System,
                        "tool" => Role::Tool,
                        _ => Role::User,
                    },
                    content: turn.content,
                    ..Default::default()
                };
                manager.ingest_turn(rust_turn);
            }
            JsonResponse::ok_empty()
        }

        JsonRequest::Compress { target } => {
            let freed = manager.compress(target);
            JsonResponse::ok(serde_json::json!({ "tokens_freed": freed }))
        }

        JsonRequest::BuildContext { query } => {
            match manager.build_context(query.as_deref()) {
                Ok(context) => JsonResponse::ok(serde_json::json!({ "context": context })),
                Err(e) => JsonResponse::err(&e.to_string()),
            }
        }

        JsonRequest::GetStats => {
            let stats = manager.get_stats();
            JsonResponse::ok(serde_json::to_value(stats).unwrap_or_default())
        }

        JsonRequest::Reset => {
            manager.reset();
            JsonResponse::ok_empty()
        }

        JsonRequest::Quit => {
            JsonResponse::ok_empty()
        }
    }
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
                turn_id += 1;
                manager.ingest_turn(Turn {
                    id: turn_id,
                    role: Role::User,
                    content: input.to_string(),
                    ..Default::default()
                });

                turn_id += 1;
                let response = format!("[Assistant would respond to: {}]", input);
                manager.ingest_turn(Turn {
                    id: turn_id,
                    role: Role::Assistant,
                    content: response.clone(),
                    ..Default::default()
                });

                println!("Assistant> {}\n", response);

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

    let content = std::fs::read_to_string(&input)
        .with_context(|| format!("Failed to read input file: {:?}", input))?;

    let turns: Vec<Turn> = serde_json::from_str(&content)
        .with_context(|| "Failed to parse input as JSON array of turns")?;

    info!("Processing {} turns", turns.len());

    for turn in turns {
        manager.ingest_turn(turn);
    }

    let context = manager.build_context(None)?;

    if let Some(output_path) = output {
        std::fs::write(&output_path, &context)
            .with_context(|| format!("Failed to write output file: {:?}", output_path))?;
        info!("Context written to {:?}", output_path);
    } else {
        println!("{}", context);
    }

    let stats = manager.get_stats();
    info!(
        "Final: {} tokens, {:.1}% utilization",
        stats.total_tokens,
        stats.utilization * 100.0
    );

    Ok(())
}

async fn run_demo(config: MemoryConfig) -> Result<()> {
    println!("SFHM Demo - Salience-First Hierarchical Memory");
    println!("==============================================\n");

    let mut manager = MemoryManager::new(config);

    println!("1. Initializing with goal and constraints...\n");
    manager.initialize(
        "Build a REST API for user authentication",
        vec![
            "Must use Rust".to_string(),
            "Must use JWT tokens".to_string(),
            "Must support OAuth2".to_string(),
        ],
    );

    println!("Initial Memory State:");
    let stats = manager.get_stats();
    println!("  Total tokens: {}", stats.total_tokens);
    println!("  Utilization: {:.2}%\n", stats.utilization * 100.0);

    println!("2. Simulating conversation turns...\n");

    let turns = vec![
        ("user", "I need help creating an authentication API."),
        ("assistant", "I'll create a REST API using Actix-web with JWT."),
        ("user", "What dependencies do we need?"),
        ("assistant", "We'll need actix-web, jsonwebtoken, and argon2."),
    ];

    for (i, (role, content)) in turns.iter().enumerate() {
        manager.ingest_turn(Turn {
            id: i as u64,
            role: if *role == "user" { Role::User } else { Role::Assistant },
            content: content.to_string(),
            ..Default::default()
        });
        println!("  Turn {}: [{}] {}", i, role, content);
    }

    println!("\n3. Building compressed context...\n");
    let context = manager.build_context(None)?;
    println!("{}\n", context);

    println!("4. Final Statistics:");
    let stats = manager.get_stats();
    println!("  Total tokens: {}", stats.total_tokens);
    println!("  Utilization: {:.2}%", stats.utilization * 100.0);

    Ok(())
}
