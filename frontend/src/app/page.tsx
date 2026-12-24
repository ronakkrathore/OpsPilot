
"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import VisualizationChart from "@/components/visualization_chart";

type QueryRoute = "analyst" | "rag" | "both" | "clarification";
type QueryStatus = "success" | "partial" | "error";

interface SourceResponse {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_start: number;
  page_end: number;
}


type ChartType =
  | "bar"
  | "line"
  | "area"
  | "scatter"
  | "histogram"
  | "boxplot"
  | "heatmap"
  | "pie"
  | "treemap"
  | "composed";

interface AxisSpec {
  field: string;
  label: string;
  data_type: "number" | "category" | "date" | null;
}

interface SeriesSpec {
  field: string;
  label: string;
  chart_type: "bar" | "line" | "area" | null;
}

interface VisualizationSpec {
  chart_type: ChartType;
  title: string;
  description: string | null;
  x_axis: AxisSpec | null;
  y_axis: AxisSpec | null;
  series: SeriesSpec[];
  data: Record<string, unknown>[];
  config: Record<string, unknown>;
}

interface VisualizationResult {
  charts: VisualizationSpec[];
}


interface QueryResponse {
  question: string;
  route: QueryRoute;
  status: QueryStatus;
  final_answer: string;
  sources: SourceResponse[];
  error: string | null;
  conversation_id: string | null;
  visualization: VisualizationResult | null;
}

interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

interface MessageResponse {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  metadata: {
    route?: QueryRoute;
    status?: QueryStatus;
    sources?: SourceResponse[];
    visualization?: VisualizationResult | null;
  } | null;
}

interface ConversationDetail extends ConversationSummary {
  messages: MessageResponse[];
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [requestError, setRequestError] = useState("");

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageResponse[]>([]);
  const [conversationLoading, setConversationLoading] = useState(false);

  const [pinnedIds, setPinnedIds] = useState<string[]>([]);
  const [openMenuId, setOpenMenuId] = useState<string | null>(null);
  const [menuPosition, setMenuPosition] = useState<{ top: number; left: number } | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");

  useEffect(() => {
    loadConversations();
  }, []);

  const latestMessageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    latestMessageRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  }, [messages]);

  async function loadConversations() {
    try {
      const response = await fetch("/api/v1/conversations");

      if (!response.ok) {
        throw new Error("Unable to load conversation history.");
      }

      const data: ConversationSummary[] = await response.json();
      setConversations(data);
    } catch (error) {
      setRequestError(
        error instanceof Error ? error.message : "Unable to load history."
      );
    }
  }

  async function loadConversation(conversationId: string) {
    setConversationLoading(true);
    setRequestError("");
    setOpenMenuId(null);

    try {
      const response = await fetch(
        `/api/v1/conversations/${conversationId}`
      );

      if (!response.ok) {
        throw new Error("Unable to load this conversation.");
      }

      const data: ConversationDetail = await response.json();

      setActiveConversationId(data.id);
      setMessages(data.messages);
      setQuestion("");
    } catch (error) {
      setRequestError(
        error instanceof Error
          ? error.message
          : "Unable to load conversation."
      );
    } finally {
      setConversationLoading(false);
    }
  }

  function startNewChat() {
    setActiveConversationId(null);
    setMessages([]);
    setQuestion("");
    setRequestError("");
    setOpenMenuId(null);
  }

  
  
async function submitQuery() {
  if (!question.trim() || loading || conversationLoading) return;

  const submittedQuestion = question.trim();

  const optimisticMessage: MessageResponse = {
    id: `pending-${Date.now()}`,
    role: "user",
    content: submittedQuestion,
    created_at: new Date().toISOString(),
    metadata: null,
  };

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => {
    controller.abort();
  }, 30_000);

  setMessages((previous) => [...previous, optimisticMessage]);
  setLoading(true);
  setRequestError("");
  setQuestion("");

  try {
    const response = await fetch("/api/v1/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question: submittedQuestion,
        conversation_id: activeConversationId,
      }),
      signal: controller.signal,
    });

    // Parse safely because a failed Next.js proxy can return HTML
    // instead of a JSON API response.
    const responseText = await response.text();

    let data: {
      detail?: string;
      error?: string;
      conversation_id?: string;
    } | null = null;

    try {
      data = responseText ? JSON.parse(responseText) : null;
    } catch {
      data = null;
    }

    if (!response.ok) {
      if (response.status >= 500 || !data) {
        throw new Error(
          "OpsPilot server is not responding. "
        );
      }

      throw new Error(
        data.detail ||
        data.error ||
        "Unable to process your query. Please try again."
      );
    }

    if (!data?.conversation_id) {
      throw new Error(
        "The server returned an invalid response. Please try again."
      );
    }

    setActiveConversationId(data.conversation_id);

    await loadConversation(data.conversation_id);
    await loadConversations();
  } catch (error) {
    // Remove the optimistic message. A failed request must not
    // appear as a completed conversation response.
    setMessages((previous) =>
      previous.filter((message) => message.id !== optimisticMessage.id)
    );

    // Restore the question so the user can retry deliberately.
    setQuestion(submittedQuestion);

    if (error instanceof DOMException && error.name === "AbortError") {
      setRequestError(
        "OpsPilot server is not responding. The request timed out."
      );
    } else if (error instanceof TypeError) {
      setRequestError(
        "OpsPilot server is not responding. "
      );
    } else {
      setRequestError(
        error instanceof Error
          ? error.message
          : "Something went wrong. Please try again."
      );
    }
  } finally {
    window.clearTimeout(timeoutId);
    setLoading(false);
  }
}



  function togglePin(conversationId: string) {
    setPinnedIds((previous) =>
      previous.includes(conversationId)
        ? previous.filter((id) => id !== conversationId)
        : [...previous, conversationId]
    );
    setOpenMenuId(null);
    setMenuPosition(null);
  }

  function beginRename(conversation: ConversationSummary) {
    setRenamingId(conversation.id);
    setRenameValue(conversation.title);
    setOpenMenuId(null);
    setMenuPosition(null);
  }

  function saveRename(conversationId: string) {
    const newTitle = renameValue.trim();

    if (!newTitle) return;

    setConversations((previous) =>
      previous.map((conversation) =>
        conversation.id === conversationId
          ? { ...conversation, title: newTitle }
          : conversation
      )
    );

    setRenamingId(null);
    setRenameValue("");
  }

  async function copyConversationLink(conversationId: string) {
    const url = `${window.location.origin}/?conversation=${conversationId}`;

    try {
      await navigator.clipboard.writeText(url);
      setOpenMenuId(null);
    } catch {
      setRequestError("Unable to copy the conversation link.");
    }
  }

  async function shareConversation(conversationId: string) {
    const url = `${window.location.origin}/?conversation=${conversationId}`;

    if (navigator.share) {
      try {
        await navigator.share({
          title: "OpsPilot Conversation",
          url,
        });
      } catch {
        // User may cancel the share dialog.
      }
    } else {
      await copyConversationLink(conversationId);
    }

    setOpenMenuId(null);
  }

  async function deleteConversation(conversationId: string) {
    const confirmed = window.confirm(
      "Are you sure you want to delete this conversation?"
    );

    if (!confirmed) return;

    setOpenMenuId(null);
    setMenuPosition(null);

    try {
      const response = await fetch(
        `/api/v1/conversations/${conversationId}`,
        { method: "DELETE" }
      );

      if (!response.ok) {
        throw new Error("Unable to delete this conversation.");
      }

      setConversations((previous) =>
        previous.filter((conversation) => conversation.id !== conversationId)
      );

      setPinnedIds((previous) =>
        previous.filter((id) => id !== conversationId)
      );

      if (activeConversationId === conversationId) {
        startNewChat();
      }
    } catch {
      setRequestError(
        "Unable to delete this conversation. Please try again."
      );
    }
  }

  const sortedConversations = [...conversations].sort((a, b) => {
    const aPinned = pinnedIds.includes(a.id);
    const bPinned = pinnedIds.includes(b.id);

    if (aPinned !== bPinned) {
      return aPinned ? -1 : 1;
    }

    return (
      new Date(b.updated_at).getTime() -
      new Date(a.updated_at).getTime()
    );
  });

  return (
    <main className="h-screen overflow-hidden bg-slate-950 text-slate-100">
      <div className="flex h-full min-h-0">
        {/* Sidebar */}
        <aside className="hidden h-full min-h-0 w-72 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60 p-5 md:flex">
          <div className="shrink-0">
            <h1 className="text-2xl font-bold tracking-tight">
              Ops<span className="text-blue-400">Pilot</span>
            </h1>

            <p className="mt-2 text-xs text-slate-500">
              Enterprise Intelligence Platform
            </p>

            <button
              onClick={startNewChat}
              className="mt-10 flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-3 text-sm font-medium text-slate-200 transition hover:border-blue-500/50 hover:bg-slate-800"
            >
              <span className="text-lg">+</span>
              New Chat
            </button>
          </div>

          {/* Independently scrolling history */}
          <div className="mt-9 flex min-h-0 flex-1 flex-col">
            <p className="mb-4 shrink-0 text-xs font-semibold uppercase tracking-wider text-slate-500">
              Recent Conversations
            </p>

            <div className="min-h-0 flex-1 space-y-1 overflow-y-auto overscroll-contain pr-1">
              {sortedConversations.length === 0 ? (
                <p className="px-2 text-xs text-slate-600">
                  No conversations yet.
                </p>
              ) : (
                sortedConversations.map((conversation) => (
                  <div
                    key={conversation.id}
                    className={`group relative flex items-center rounded-lg transition ${
                      activeConversationId === conversation.id
                        ? "bg-blue-500/10"
                        : "hover:bg-slate-800"
                    }`}
                  >
                    {renamingId === conversation.id ? (
                      <form
                        className="flex min-w-0 flex-1 gap-1 p-2"
                        onSubmit={(event) => {
                          event.preventDefault();
                          saveRename(conversation.id);
                        }}
                      >
                        <input
                          autoFocus
                          value={renameValue}
                          onChange={(event) =>
                            setRenameValue(event.target.value)
                          }
                          className="min-w-0 flex-1 rounded bg-slate-950 px-2 py-1 text-xs text-slate-200 outline-none"
                        />
                        <button
                          type="submit"
                          className="text-xs text-blue-400"
                        >
                          Save
                        </button>
                      </form>
                    ) : (
                      <>
                        <button
                          onClick={() => loadConversation(conversation.id)}
                          className={`min-w-0 flex-1 truncate px-3 py-3 text-left text-sm ${
                            activeConversationId === conversation.id
                              ? "text-blue-400"
                              : "text-slate-400 group-hover:text-slate-200"
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            {pinnedIds.includes(conversation.id) && (
                              <span className="shrink-0 text-blue-400">
                                <svg
                                  width="13"
                                  height="13"
                                  viewBox="0 0 24 24"
                                  fill="none"
                                  stroke="currentColor"
                                  strokeWidth="2"
                                  strokeLinecap="round"
                                  strokeLinejoin="round"
                                >
                                  <path d="m16 3 5 5-4 1-4 4-1 5-3-3-5 5" />
                                  <path d="m8 8 8 8" />
                                </svg>
                              </span>
                            )}
                            <span className="truncate">{conversation.title}</span>
                          </span>
                        </button>

                        {/* Three-dot options trigger */}
                        <button
                          type="button"
                          onClick={(event) => {
                            event.stopPropagation();
                            if (openMenuId === conversation.id) {
                              setOpenMenuId(null);
                              setMenuPosition(null);
                              return;
                            }
                            const rect = event.currentTarget.getBoundingClientRect();
                            const menuWidth = 280;
                            const menuHeight = 330;
                            const left = Math.min(
                              rect.right - 8,
                              window.innerWidth - menuWidth - 12
                            );
                            const top = Math.max(
                              12,
                              Math.min(rect.top - 8, window.innerHeight - menuHeight - 12)
                            );
                            setMenuPosition({ top, left: Math.max(12, left) });
                            setOpenMenuId(conversation.id);
                          }}
                          className={`mr-2 shrink-0 rounded-md p-2 text-slate-400 transition hover:bg-slate-700 hover:text-slate-100 focus:opacity-100 ${
                            openMenuId === conversation.id || activeConversationId === conversation.id
                              ? "opacity-100"
                              : "opacity-0 group-hover:opacity-100"
                          }`}
                          aria-label="Conversation options"
                          aria-expanded={openMenuId === conversation.id}
                        >
                          <svg
                            width="17"
                            height="17"
                            viewBox="0 0 24 24"
                            fill="currentColor"
                            aria-hidden="true"
                          >
                            <circle cx="5" cy="12" r="1.7" />
                            <circle cx="12" cy="12" r="1.7" />
                            <circle cx="19" cy="12" r="1.7" />
                          </svg>
                        </button>
                      </>
                    )}

                    {/* ChatGPT-style floating options menu, using the OpsPilot color palette */}
                    {openMenuId === conversation.id && menuPosition && (
                      <>
                        <button
                          type="button"
                          aria-label="Close conversation options"
                          className="fixed inset-0 z-40 cursor-default"
                          onClick={() => {
                            setOpenMenuId(null);
                            setMenuPosition(null);
                          }}
                        />
                        <div
                          className="fixed z-50 w-[280px] rounded-2xl border border-slate-700 bg-slate-900 p-2 shadow-2xl shadow-black/50"
                          style={{ top: menuPosition.top, left: menuPosition.left }}
                          role="menu"
                        >
                          <button
                            role="menuitem"
                            onClick={() => { togglePin(conversation.id); setMenuPosition(null); }}
                            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-slate-200 transition hover:bg-slate-800"
                          >
                            <svg className="h-5 w-5 shrink-0 text-slate-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="m16 3 5 5-4 1-4 4-1 5-3-3-5 5"/><path d="m8 8 8 8"/></svg>
                            <span className="flex-1">{pinnedIds.includes(conversation.id) ? "Unpin" : "Pin"}</span>
                          </button>
                          <button
                            role="menuitem"
                            onClick={() => { beginRename(conversation); setMenuPosition(null); }}
                            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-slate-200 transition hover:bg-slate-800"
                          >
                            <svg className="h-5 w-5 shrink-0 text-slate-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="m16 4 4 4L8 20H4v-4L16 4Z"/><path d="m14 6 4 4"/></svg>
                            <span className="flex-1">Rename</span>
                          </button>
                          <button
                            role="menuitem"
                            onClick={() => { shareConversation(conversation.id); setMenuPosition(null); }}
                            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-slate-200 transition hover:bg-slate-800"
                          >
                            <svg className="h-5 w-5 shrink-0 text-slate-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 16V3"/><path d="m7 8 5-5 5 5"/><path d="M5 13v6a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-6"/></svg>
                            <span className="flex-1">Share</span>
                          </button>
                          <button
                            role="menuitem"
                            onClick={() => { copyConversationLink(conversation.id); setMenuPosition(null); }}
                            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-slate-200 transition hover:bg-slate-800"
                          >
                            <svg className="h-5 w-5 shrink-0 text-slate-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></svg>
                            <span className="flex-1">Copy link</span>
                          </button>
                          <div className="my-1 border-t border-slate-700" />
                          <button
                            role="menuitem"
                            onClick={() => { deleteConversation(conversation.id); setMenuPosition(null); }}
                            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-red-400 transition hover:bg-red-500/10"
                          >
                            <svg className="h-5 w-5 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="m19 6-1 14H6L5 6"/><path d="M10 11v5M14 11v5"/></svg>
                            <span className="flex-1">Delete</span>
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="shrink-0 border-t border-slate-800 pt-4 text-xs text-slate-600">
            OpsPilot v1.0
          </div>
        </aside>

        {/* Main workspace */}
        <section className="flex min-h-0 min-w-0 flex-1 flex-col">
          <header className="flex h-16 shrink-0 items-center justify-between border-b border-slate-800 px-6 md:px-10">
            <p className="truncate text-sm text-slate-400">
              Workspace /{" "}
              <span className="text-slate-200">
                {activeConversationId
                  ? conversations.find(
                      (item) => item.id === activeConversationId
                    )?.title || "Conversation"
                  : "New Chat"}
              </span>
            </p>

            
          </header>

          {/* Conversation scroll area */}
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain">
            <div className="mx-auto flex min-h-full w-full max-w-4xl flex-1 flex-col px-6 py-8 md:px-10">
              <div className="min-h-0 flex-1">
                {conversationLoading ? (
                  <div className="flex h-full items-center justify-center">
                    <p className="text-sm text-blue-400">
                      Loading conversation...
                    </p>
                  </div>
                ) : messages.length === 0 ? (
                  <div className="flex min-h-full flex-col justify-center">
                    <div className="mb-12">
                      <p className="mb-4 text-sm font-medium text-blue-400">
                        ENTERPRISE OPERATIONS INTELLIGENCE
                      </p>

                      <h2 className="text-4xl font-semibold tracking-tight md:text-5xl">
                        What would you like
                        <br />
                        to <span className="text-blue-400">investigate?</span>
                      </h2>

                      <p className="mt-5 max-w-xl text-sm leading-6 text-slate-400">
                        Ask questions about business data, internal policies,
                        or both. OpsPilot routes your query to the appropriate
                        agents.
                      </p>
                    </div>

                    <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center">
                      <div className="text-2xl text-slate-600">✳</div>
                      <p className="mt-3 text-sm font-medium text-slate-400">
                        Your investigation starts here
                      </p>
                      <p className="mt-2 text-xs text-slate-600">
                        Submit a question to begin.
                      </p>
                    </div>
                  </div>
                ) : (
                    <div className="space-y-8">
                      {messages.map((message, index) => (
                        <div
                          key={message.id}
                          ref={index === messages.length - 1 ? latestMessageRef : null}
                          className="scroll-mt-6"
                        >
                          {message.role === "user" ? (
                            <div className="ml-auto max-w-[85%] rounded-2xl bg-blue-600/15 px-5 py-4 text-sm leading-7 text-slate-100">
                              {message.content}
                            </div>
                          ) : (
                            <div className="space-y-4">
                              <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                                <p className="mb-4 text-xs font-semibold uppercase tracking-wider text-slate-500">
                                  OpsPilot Response
                                </p>

                                <div className="prose prose-invert max-w-none prose-headings:font-semibold prose-headings:text-slate-100 prose-p:text-sm prose-p:leading-7 prose-p:text-slate-300 prose-strong:text-slate-100 prose-li:text-sm prose-li:leading-7 prose-li:text-slate-300 prose-a:text-blue-400 prose-blockquote:border-blue-500 prose-blockquote:text-slate-400">
                                  <ReactMarkdown
                                    remarkPlugins={[remarkGfm]}
                                    components={{
                                      table: ({ children }) => (
                                        <div className="my-5 overflow-x-auto rounded-lg border border-slate-700">
                                          <table className="w-full border-collapse text-left text-sm">
                                            {children}
                                          </table>
                                        </div>
                                      ),
                                      th: ({ children }) => (
                                        <th className="border-b border-slate-700 bg-slate-800 px-4 py-3 font-semibold text-slate-200">
                                          {children}
                                        </th>
                                      ),
                                      td: ({ children }) => (
                                        <td className="border-b border-slate-800 px-4 py-3 align-top text-slate-300">
                                          {children}
                                        </td>
                                      ),
                                      code: ({ children }) => (
                                        <code className="rounded bg-slate-800 px-1.5 py-0.5 text-blue-300">
                                          {children}
                                        </code>
                                      ),
                                    }}
                                  >
                                    {message.content || "No answer was returned."}
                                  </ReactMarkdown>
                                </div>
                              </div>

                              {message.metadata?.visualization?.charts?.map((chart, index) => (
                                <VisualizationChart
                                  key={`${message.id}-chart-${index}`}
                                  chart={chart}
                                />
                              ))}

                              {message.metadata?.sources &&
                                message.metadata.sources.length > 0 && (
                                  <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                                    <p className="mb-4 text-xs font-semibold uppercase tracking-wider text-slate-500">
                                      Sources ({message.metadata.sources.length})
                                    </p>

                                    <div className="space-y-4">
                                      {message.metadata.sources.map((source) => (
                                        <div
                                          key={source.chunk_id}
                                          className="border-b border-slate-800 pb-4 last:border-0 last:pb-0"
                                        >
                                          <p className="text-sm font-medium text-slate-200">
                                            {source.filename}
                                          </p>
                                          <p className="mt-1 text-xs text-slate-500">
                                            Document: {source.document_id}
                                          </p>
                                          <p className="mt-1 text-xs text-blue-400">
                                            Pages {source.page_start}
                                            {source.page_end !== source.page_start
                                              ? `–${source.page_end}`
                                              : ""}
                                          </p>
                                        </div>
                                      ))}
                                    </div>
                                  </div>
                                )}
                            </div>
                          )}
                        </div>
                      ))}

                      {loading && (
                        <div className="rounded-xl border border-slate-800 p-6">
                          <p className="text-sm text-blue-400">
                            Processing your query...
                          </p>
                          <p className="mt-2 text-xs text-slate-500">
                            Your request is being handled by OpsPilot agents.
                          </p>
                        </div>
                      )}
                    </div>
                  )}

                  {requestError && (
                    <div className="mt-6 rounded-2xl border border-red-500/20 bg-red-500/5 p-5">
                      <p className="text-sm font-medium text-red-400">
                        OpsPilot couldn't complete this request
                      </p>
                      <p className="mt-2 text-sm leading-6 text-slate-300">
                        {requestError}
                      </p>
                    </div>
                  )}

                </div>
              </div>
            </div>

          {/* Fixed composer */}
          <div className="shrink-0 border-t border-slate-800 bg-slate-950 px-6 py-4 md:px-10">
            <div className="mx-auto max-w-4xl rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-xl shadow-black/20">
              <textarea
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    submitQuery();
                  }
                }}
                placeholder="Ask about orders, revenue, procurement policies..."
                rows={3}
                disabled={loading || conversationLoading}
                className="w-full resize-none bg-transparent text-sm leading-6 text-slate-100 outline-none placeholder:text-slate-600 disabled:opacity-50"
              />

              <div className="flex items-center justify-between border-t border-slate-800 pt-4">
                <p className="text-xs text-slate-500">
                  Analyst · RAG · Combined intelligence
                </p>

                <button
                  onClick={submitQuery}
                  disabled={
                    !question.trim() || loading || conversationLoading
                  }
                  className="rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {loading ? "Processing..." : "Send →"}
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}



