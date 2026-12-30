//! Host-side face of the shared decision head (`sdk/decision/head.zig`): request parsing, prompt building
//! and joint-head scoring live in the SDK so model plugins and a text trunk share one implementation.

const head = @import("../sdk/decision/head.zig");

pub const MAX_LENGTH = head.MAX_LENGTH;
pub const Request = head.Request;
pub const parse = head.parse;
pub const QType = head.QType;
pub const Option = head.Option;
pub const Question = head.Question;
pub const Questions = head.Questions;
pub const Encoded = head.Encoded;
pub const HeadFormat = head.HeadFormat;
pub const HeadConfig = head.HeadConfig;
pub const AdapterHead = head.AdapterHead;
pub const LoadedHead = head.LoadedHead;
pub const resolveMaxLength = head.resolveMaxLength;
pub const resolveMaxLengthBudget = head.resolveMaxLengthBudget;
pub const buildPrompt = head.buildPrompt;
pub const checkPromptFlavor = head.checkPromptFlavor;
pub const checkHead = head.checkHead;
pub const scoreHidden = head.scoreHidden;
pub const appendAnswers = head.appendAnswers;
pub const loadHead = head.loadHead;
pub const headStampKey = head.headStampKey;
