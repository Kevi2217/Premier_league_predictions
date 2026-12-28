use std::fmt;

/// Every way the program can fail.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// Wrong command-line arguments.
    Usage(String),
    /// Unreadable, malformed or insufficient input, or output that cannot be written.
    Input(String),
    /// The optimiser stopped before reaching the gradient tolerance.
    Convergence(String),
    /// The fitted rho makes the Dixon-Coles adjustment non-positive for a forecast match.
    Infeasible(String),
}

impl Error {
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Input(_) => 3,
            Self::Convergence(_) => 4,
            Self::Infeasible(_) => 5,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Usage(text)
        | Self::Input(text)
        | Self::Convergence(text)
        | Self::Infeasible(text)) = self;
        formatter.write_str(text)
    }
}
